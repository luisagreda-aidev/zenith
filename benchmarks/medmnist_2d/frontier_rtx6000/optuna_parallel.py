#!/usr/bin/env python3
"""
Zenith Frontier v3 — Parallel Optuna + MAP-Elites Runner for RTX 6000 (Vast.ai)
================================================================================
Designed to saturate 1x RTX 6000 Ada (48 GB) or RTX PRO 6000 (96 GB) via:
- 100% VRAM-resident MedMNIST2D datasets + GPU augmentations
- Lock-free parallel Optuna via `JournalStorage` + `TPESampler(multivariate=True, constant_liar=True)`
- Aggressive early pruning via `HyperbandPruner`
- Three strict ultra-small leagues: `nano` (<=50K), `micro` (<=150K), `tiny` (<=300K)
- Strict `val`-only HPO followed by unbiased multi-seed held-out `test` ablation gate

Usage:
    # 1. Discover novel frontier cells via MAP-Elites
    python benchmarks/medmnist_2d/frontier_rtx6000/optuna_parallel.py \
        --mode discover --dataset pathmnist --tiers nano micro tiny --generations 5

    # 2. Run parallel Optuna HPO worker (launch 4-12 processes concurrently!)
    python benchmarks/medmnist_2d/frontier_rtx6000/optuna_parallel.py \
        --mode hpo --dataset pathmnist --tier micro --n_trials 30 --epochs 80

    # 3. Run multi-seed fair ablation gate vs ConvNeXtMicro / MBConvSE / StarNetMicro & ResNet-50
    python benchmarks/medmnist_2d/frontier_rtx6000/optuna_parallel.py \
        --mode ablate --dataset pathmnist --tier micro --epochs 100 --seeds 42 43 44
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict

import optuna
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from benchmarks.medmnist_2d.frontier_rtx6000.race_v5_vs_v4 import run_v5_head_to_head
from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer, TrainConfig
from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import VRAMMedMNISTDataset
from zenith_core.frontier import (
    FRONTIER_FAMILIES,
    FrontierCellGenome,
    FrontierDiscoveryEngine,
    MAPElitesArchive,
    build_frontier_model,
)


def _write_live_status(output_dir: str, dataset_name: str, tier: str, payload: Dict):
    """Atomic JSON status heartbeat consumed live by `live_dashboard.py` (port 8080)."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"live_status_{dataset_name}_{tier}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    payload = dict(payload)
    payload["updated_at"] = datetime.now().strftime("%H:%M:%S")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def _make_journal_storage(journal_path: str):
    parent = os.path.dirname(journal_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # JournalFileOpenLock works across both Linux (Vast.ai) and Windows (no symlink admin privs)
    lock_obj = optuna.storages.journal.JournalFileOpenLock(journal_path)
    backend = optuna.storages.journal.JournalFileBackend(journal_path, lock_obj=lock_obj)
    return optuna.storages.JournalStorage(backend)


def adaptive_schedule_for_dataset(n_train: int, base_inner_epochs: int, base_epochs: int) -> Dict:
    """
    Scale batch size, discovery epochs, and val eval cadence by dataset size so
    165K-image datasets (`tissuemnist`) get the same rich gradient-step budget as
    small datasets without taking 15x longer!
    """
    if n_train >= 60_000:
        return {
            "inner_epochs": min(base_inner_epochs, 6),
            "discover_bs": 1024,
            "hpo_bs_choices": [512, 1024, 2048],
            "epochs": min(base_epochs, 55),
            "eval_every": 3,
        }
    if n_train >= 20_000:
        return {
            "inner_epochs": min(base_inner_epochs, 10),
            "discover_bs": 512,
            "hpo_bs_choices": [256, 512, 1024],
            "epochs": min(base_epochs, 70),
            "eval_every": 2,
        }
    return {
        "inner_epochs": base_inner_epochs,
        "discover_bs": 256,
        "hpo_bs_choices": [128, 256, 512],
        "epochs": base_epochs,
        "eval_every": 2 if base_epochs >= 50 else 1,
    }


def run_hpo_worker(
    dataset_name: str,
    tier: str,
    n_trials: int,
    epochs: int,
    output_dir: str,
    device: torch.device,
    archive_path: str,
    use_compile: bool = False,
    adaptive: bool = True,
) -> Dict:
    """Single parallel Optuna worker sharing a lock-free JournalStorage across processes."""
    ds = VRAMMedMNISTDataset.from_medmnist(dataset_name, device=device)
    sched = (
        adaptive_schedule_for_dataset(ds.splits["train"][0].size(0), 16, epochs)
        if adaptive
        else {"epochs": epochs, "hpo_bs_choices": [128, 256, 512], "eval_every": 1}
    )
    eff_epochs = int(sched["epochs"])
    bs_choices = list(sched["hpo_bs_choices"])
    eval_every = int(sched["eval_every"])
    os.makedirs(output_dir, exist_ok=True)
    journal_path = os.path.join(output_dir, f"optuna_{dataset_name}_{tier}.journal")
    storage = _make_journal_storage(journal_path)

    # Load discovered genomes from MAP-Elites archive if available, else use frontier presets
    candidate_genomes: Dict[str, FrontierCellGenome] = {
        fam: FrontierCellGenome.preset(fam) for fam in FRONTIER_FAMILIES
    }
    if archive_path and os.path.exists(archive_path):
        archive = MAPElitesArchive.load(archive_path)
        for cell in archive.leaderboard(tier=tier):
            candidate_genomes[f"evolved_{cell.family}_{cell.fingerprint[:6]}"] = (
                FrontierCellGenome.from_dict(cell.genome_dict)
            )

    genome_keys = sorted(candidate_genomes.keys())
    study_name = f"zenith_frontier_{dataset_name}_{tier}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(multivariate=True, constant_liar=True),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=max(4, eff_epochs // 10),
            max_resource=eff_epochs,
            reduction_factor=3,
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        gkey = trial.suggest_categorical("genome_key", genome_keys)
        depth_choice = trial.suggest_categorical("stage_depths", ["1-1-1", "1-2-1", "1-2-2"])
        stage_depths = tuple(int(x) for x in depth_choice.split("-"))

        lr = trial.suggest_float("lr", 5e-4, 6e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 8e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", bs_choices)
        drop_path = trial.suggest_float("drop_path", 0.0, 0.25)
        dropout = trial.suggest_float("dropout", 0.0, 0.3)
        mixup_alpha = trial.suggest_categorical("mixup_alpha", [0.0, 0.2, 0.4])
        cutmix_alpha = trial.suggest_categorical("cutmix_alpha", [0.0, 0.2, 0.4])
        label_smoothing = trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1])
        vflip_prob = trial.suggest_categorical("vflip_prob", [0.0, 0.5])
        rot90_prob = trial.suggest_categorical("rot90_prob", [0.0, 0.5, 0.75])
        color_jitter = trial.suggest_categorical("color_jitter", [0.0, 0.15, 0.3])
        use_class_weights = trial.suggest_categorical("use_class_weights", [False, True])

        model, dim, params = build_frontier_model(
            in_channels=ds.n_channels,
            num_classes=ds.n_classes,
            genome=candidate_genomes[gkey],
            tier=tier,
            stage_depths=stage_depths,
            drop_path_rate=drop_path,
            dropout=dropout,
        )
        trial.set_user_attr("num_params", params)
        trial.set_user_attr("base_dim", dim)

        cfg = TrainConfig(
            epochs=eff_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            vflip_prob=vflip_prob,
            rot90_prob=rot90_prob,
            color_jitter=color_jitter,
            use_class_weights=use_class_weights,
            eval_every=eval_every,
            use_compile=use_compile,
            seed=42 + trial.number,
        )
        trainer = FrontierTrainer(model, ds, cfg)
        val_curve = []
        genome_obj = candidate_genomes[gkey]

        def on_epoch(ep: int, val_auc: float):
            val_curve.append(round(float(val_auc), 5))
            best_so_far = max(val_curve)
            try:
                study_best = max(study.best_value, best_so_far)
            except ValueError:
                study_best = best_so_far
            _write_live_status(
                output_dir,
                dataset_name,
                tier,
                {
                    "phase": "hpo",
                    "epoch": ep + 1,
                    "total_epochs": eff_epochs,
                    "trial": trial.number + 1,
                    "family": genome_obj.family_signature(),
                    "dag": genome_obj.describe(),
                    "num_params": params,
                    "compression_vs_resnet50": round(25_557_032 / max(params, 1), 2),
                    "val_auc": float(val_auc),
                    "best_val_auc": float(study_best),
                    "val_curve": val_curve[-60:],
                },
            )
            trial.report(val_auc, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        res = trainer.fit(epoch_callback=on_epoch, eval_test=False)
        return float(res["val_auc"])

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_gkey = study.best_params.get("genome_key")
    summary = {
        "dataset": dataset_name,
        "tier": tier,
        "study_name": study_name,
        "n_completed_trials": len(study.trials),
        "best_val_auc": float(study.best_value),
        "best_params": study.best_params,
        "best_genome_dict": (
            candidate_genomes[best_gkey].to_dict() if best_gkey in candidate_genomes else None
        ),
        "best_num_params": study.best_trial.user_attrs.get("num_params"),
        "timestamp": datetime.now().isoformat(),
    }
    out_file = os.path.join(output_dir, f"hpo_best_{dataset_name}_{tier}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"✅ HPO [{dataset_name} | {tier}] Best Val AUC={summary['best_val_auc']:.4f} | Params={summary['best_num_params']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Zenith Frontier v3 — RTX 6000 Parallel Runner")
    parser.add_argument("--mode", choices=["discover", "hpo", "ablate", "all"], default="all")
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--tier", choices=["nano", "micro", "tiny"], default="micro")
    parser.add_argument("--tiers", nargs="+", default=["nano", "micro", "tiny"])
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--offspring", type=int, default=4)
    parser.add_argument("--inner_epochs", type=int, default=15)
    parser.add_argument("--n_trials", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--output_dir", type=str, default="benchmarks/medmnist_2d/frontier_results")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--adaptive", action="store_true", help="Auto-scale batch_size & epochs by dataset size")
    parser.add_argument("--resume", action="store_true", help="Reuse existing map_elites archive if already complete")
    parser.add_argument("--with_v5", action="store_true", help="Automatically race Zenith Frontier v5 Looped after v4 ablation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(ds_dir, exist_ok=True)
    archive_path = os.path.join(ds_dir, f"map_elites_{args.dataset}_{args.tier}.json")

    if args.mode in ("discover", "all"):
        skip_discover = False
        if args.resume and os.path.isfile(archive_path):
            existing_arch = MAPElitesArchive.load(archive_path)
            if len(existing_arch.leaderboard(tier=args.tier)) >= len(FRONTIER_FAMILIES):
                print(f"♻️  Resuming existing MAP-Elites archive ({archive_path})", flush=True)
                skip_discover = True

        if not skip_discover:
            ds = VRAMMedMNISTDataset.from_medmnist(args.dataset, device=device)
            sched = (
                adaptive_schedule_for_dataset(ds.splits["train"][0].size(0), args.inner_epochs, args.epochs)
                if args.adaptive
                else {"inner_epochs": args.inner_epochs, "discover_bs": 256, "eval_every": 1}
            )
            tiers_to_run = args.tiers if args.mode == "discover" else [args.tier]
            for t in tiers_to_run:
                _write_live_status(
                    ds_dir,
                    args.dataset,
                    t,
                    {
                        "phase": "discover",
                        "epoch": 0,
                        "total_epochs": int(sched["inner_epochs"]),
                        "trial": 0,
                    },
                )
            engine = FrontierDiscoveryEngine(ds, tiers=tiers_to_run)
            archive = engine.discover(
                generations=args.generations,
                offspring_per_gen=args.offspring,
                inner_epochs=int(sched["inner_epochs"]),
                batch_size=int(sched["discover_bs"]),
                eval_every=int(sched["eval_every"]),
                use_compile=args.compile,
                live_status_dir=ds_dir,
                archive_save_path=archive_path,
            )
            archive.save(archive_path)

    if args.mode in ("hpo", "all"):
        run_hpo_worker(
            dataset_name=args.dataset,
            tier=args.tier,
            n_trials=args.n_trials,
            epochs=args.epochs,
            output_dir=ds_dir,
            device=device,
            archive_path=archive_path,
            use_compile=args.compile,
            adaptive=args.adaptive,
        )

    if args.mode in ("ablate", "all"):
        ds = VRAMMedMNISTDataset.from_medmnist(args.dataset, device=device)
        sched = (
            adaptive_schedule_for_dataset(ds.splits["train"][0].size(0), args.inner_epochs, args.epochs)
            if args.adaptive
            else {"epochs": args.epochs, "discover_bs": 256, "eval_every": 1}
        )
        ablate_epochs = int(sched["epochs"])
        engine = FrontierDiscoveryEngine(ds, tiers=[args.tier])

        hpo_best_path = os.path.join(ds_dir, f"hpo_best_{args.dataset}_{args.tier}.json")
        champion = None
        stage_depths = None
        drop_path_rate = 0.1
        dropout = 0.15
        train_cfg_base = None
        hpo_bp: Dict = {}

        if os.path.exists(hpo_best_path):
            with open(hpo_best_path, "r", encoding="utf-8") as f:
                hpo = json.load(f)
            hpo_bp = dict(hpo.get("best_params", {}))
            if hpo.get("best_genome_dict"):
                champion = FrontierCellGenome.from_dict(hpo["best_genome_dict"])
            if "stage_depths" in hpo_bp:
                stage_depths = tuple(int(x) for x in hpo_bp["stage_depths"].split("-"))
            drop_path_rate = float(hpo_bp.get("drop_path", drop_path_rate))
            dropout = float(hpo_bp.get("dropout", dropout))
            train_cfg_base = TrainConfig(
                epochs=ablate_epochs,
                batch_size=int(hpo_bp.get("batch_size", sched["discover_bs"])),
                lr=float(hpo_bp.get("lr", 2e-3)),
                weight_decay=float(hpo_bp.get("weight_decay", 2e-2)),
                label_smoothing=float(hpo_bp.get("label_smoothing", 0.05)),
                mixup_alpha=float(hpo_bp.get("mixup_alpha", 0.2)),
                cutmix_alpha=float(hpo_bp.get("cutmix_alpha", 0.2)),
                vflip_prob=float(hpo_bp.get("vflip_prob", 0.0)),
                rot90_prob=float(hpo_bp.get("rot90_prob", 0.0)),
                color_jitter=float(hpo_bp.get("color_jitter", 0.0)),
                use_class_weights=bool(hpo_bp.get("use_class_weights", False)),
                eval_every=int(sched["eval_every"]),
                tta_mode="auto",
                use_compile=args.compile,
            )

        if champion is None and os.path.exists(archive_path):
            arch = MAPElitesArchive.load(archive_path)
            top = arch.leaderboard(tier=args.tier)
            if top:
                champion = FrontierCellGenome.from_dict(top[0].genome_dict)

        if champion is None:
            champion = FrontierCellGenome.preset("hybrid")

        _write_live_status(
            ds_dir,
            args.dataset,
            args.tier,
            {
                "phase": "ablate_v4",
                "epoch": 0,
                "total_epochs": ablate_epochs,
                "family": champion.family_signature(),
                "dag": champion.describe(),
            },
        )
        report = engine.run_ablation_gate(
            champion_genome=champion,
            tier=args.tier,
            seeds=args.seeds,
            epochs=ablate_epochs,
            export_dir=ds_dir,
            use_compile=args.compile,
            stage_depths=stage_depths,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
            train_cfg_base=train_cfg_base,
            live_status_dir=ds_dir,
        )
        print(
            f"🏆 ABLATION v4 [{args.dataset} | {args.tier}] "
            f"Frontier Test TTA AUC={report['frontier']['test_tta_auc_mean']:.4f} "
            f"(Params={report['frontier']['num_params']:,}, "
            f"Δ vs best baseline={report['delta_auc_vs_best_matched_baseline']:+.4f}, "
            f"Beats ResNet-50={report['beats_official_resnet50']})",
            flush=True,
        )

        if args.with_v5:
            _write_live_status(
                ds_dir,
                args.dataset,
                args.tier,
                {
                    "phase": "race_v5_looped",
                    "epoch": 0,
                    "total_epochs": ablate_epochs,
                    "family": champion.family_signature(),
                    "dag": champion.describe(),
                    "num_params": report["frontier"]["num_params"],
                    "compression_vs_resnet50": report["frontier"]["compression_vs_resnet50"],
                },
            )
            loops_for_tier = (
                (2, 2, 3) if args.tier == "nano" else (2, 3, 4) if args.tier == "micro" else (2, 4, 5)
            )
            v5_res = run_v5_head_to_head(
                dataset=ds,
                genome=champion,
                tier=args.tier,
                stage_loops=loops_for_tier,
                test_extra_loops=2,
                seeds=args.seeds,
                epochs=ablate_epochs,
                train_cfg_overrides={**hpo_bp, "eval_every": int(sched["eval_every"])},
                v4_ablation_report=report,
                output_dir=ds_dir,
            )
            v5_m = v5_res["v5_looped"]
            print(
                f"🚀 RACE v5 LOOPED [{args.dataset} | {args.tier}] "
                f"v5 TEST TTA AUC={v5_m['test_tta_auc_mean']:.4f}±{v5_m['test_tta_auc_std']:.4f} "
                f"(Δ vs v4={v5_res['delta_v5_vs_v4']:+.4f}, depth={v5_m['effective_depth_train']}→{v5_m['effective_depth_eval']}, "
                f"Beats MedMNIST Best={v5_res['beats_official_medmnist_best']}, "
                f"Beats 2025 SOTA={v5_res['beats_literature_sota_2025']})",
                flush=True,
            )

        _write_live_status(
            ds_dir,
            args.dataset,
            args.tier,
            {
                "phase": "done",
                "epoch": ablate_epochs,
                "total_epochs": ablate_epochs,
                "family": champion.family_signature(),
                "dag": champion.describe(),
                "num_params": report["frontier"]["num_params"],
                "compression_vs_resnet50": report["frontier"]["compression_vs_resnet50"],
                "best_val_auc": report["frontier"]["test_tta_auc_mean"],
            },
        )


if __name__ == "__main__":
    main()
