#!/usr/bin/env python3
"""
Zenith Frontier v5 (Looped Recurrent-Depth + Deep Supervision) vs. v4 vs. Baselines vs. SOTA
=============================================================================================
Head-to-head fair multi-seed audit on official MedMNIST2D held-out `test` split:
- Loads the winning discovered genome + Optuna HPO recipe from v4 (`ablation_*` / `hpo_best_*`)
  or uses the Zenith Hyper-Cell (`hybrid`) preset.
- Calibrates **Zenith Frontier v5 (`ZenithLoopedFrontierNet`)** strictly within the EXACT SAME
  parameter cap (`nano <= 50K`, `micro <= 150K`, `tiny <= 300K`).
- Trains with multi-loop **Deep Supervision**, evaluates **Test-Time Compute Scaling**
  (extra loops + inverse-entropy confidence tail blending) strictly selecting TTA on `val`,
  and audits held-out `test` ONCE across multiple seeds.
- Compares v5 directly against v4 Unrolled, Best Matched-Param Baseline, Official MedMNIST v2
  Best (incl. Google AutoML Vision & ResNet-50 224²), and 2025 Literature SOTA (`MedViTV2-L 45M`).

Usage:
    python benchmarks/medmnist_2d/frontier_rtx6000/race_v5_vs_v4.py \
        --dataset dermamnist --tier micro --epochs 100 --seeds 42 43 44
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer, TrainConfig
from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import (
    MEDMNIST2D_LITERATURE_SOTA,
    MEDMNIST2D_OFFICIAL_BEST,
    VRAMMedMNISTDataset,
)
from zenith_core.frontier import (
    PARAM_TIERS,
    FrontierCellGenome,
    build_looped_frontier_model,
)


def run_v5_head_to_head(
    dataset: VRAMMedMNISTDataset,
    genome: FrontierCellGenome,
    tier: str = "micro",
    stage_loops: Tuple[int, int, int] = (2, 3, 4),
    test_extra_loops: int = 2,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 80,
    train_cfg_overrides: Optional[Dict] = None,
    v4_ablation_report: Optional[Dict] = None,
    output_dir: Optional[str] = None,
) -> Dict:
    """Train & audit Zenith Frontier v5 across seeds and compare vs v4 + Baselines + SOTA."""
    overrides = dict(train_cfg_overrides or {})
    drop_path = float(overrides.pop("drop_path", 0.1))
    dropout = float(overrides.pop("dropout", 0.15))

    per_seed = []
    for s in seeds:
        model, dim, params = build_looped_frontier_model(
            in_channels=dataset.n_channels,
            num_classes=dataset.n_classes,
            genome=genome,
            tier=tier,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            drop_path_rate=drop_path,
            dropout=dropout,
            is_multilabel=dataset.is_multilabel,
        )
        cfg = TrainConfig(
            epochs=epochs,
            batch_size=int(overrides.get("batch_size", 256)),
            lr=float(overrides.get("lr", 2e-3)),
            weight_decay=float(overrides.get("weight_decay", 2e-2)),
            label_smoothing=float(overrides.get("label_smoothing", 0.05)),
            mixup_alpha=float(overrides.get("mixup_alpha", 0.2)),
            cutmix_alpha=float(overrides.get("cutmix_alpha", 0.2)),
            vflip_prob=float(overrides.get("vflip_prob", 0.0)),
            rot90_prob=float(overrides.get("rot90_prob", 0.0)),
            color_jitter=float(overrides.get("color_jitter", 0.0)),
            use_class_weights=bool(overrides.get("use_class_weights", False)),
            eval_every=int(overrides.get("eval_every", 1)),
            tta_mode="auto",
            seed=int(s),
        )
        trainer = FrontierTrainer(model, dataset, cfg)
        res = trainer.fit(eval_test=True)
        res["seed"] = int(s)
        res["base_dim"] = int(dim)
        res["effective_depth_train"] = model.effective_depth(eval_mode=False)
        res["effective_depth_eval"] = model.effective_depth(eval_mode=True)
        per_seed.append(res)

    v5_tta_mean = float(np.mean([r["test_tta_auc"] for r in per_seed]))
    v5_tta_std = float(np.std([r["test_tta_auc"] for r in per_seed]))
    v5_raw_mean = float(np.mean([r["test_auc"] for r in per_seed]))
    v5_acc_mean = float(np.mean([r["test_tta_acc"] for r in per_seed]))

    official_best = MEDMNIST2D_OFFICIAL_BEST.get(dataset.name)
    lit_sota = MEDMNIST2D_LITERATURE_SOTA.get(dataset.name)

    v4_tta_mean = (
        float(v4_ablation_report["frontier"]["test_tta_auc_mean"])
        if v4_ablation_report and "frontier" in v4_ablation_report
        else None
    )
    best_baseline_mean = (
        max(
            (float(b["test_tta_auc_mean"]) for b in v4_ablation_report.get("baselines", {}).values()),
            default=None,
        )
        if v4_ablation_report
        else None
    )

    summary = {
        "dataset": dataset.name,
        "tier": tier,
        "tier_param_cap": PARAM_TIERS[tier],
        "genome_family": genome.family_signature(),
        "genome_dag": genome.describe(),
        "stage_loops": list(stage_loops),
        "test_extra_loops": int(test_extra_loops),
        "v5_looped": {
            "base_dim": per_seed[0]["base_dim"],
            "num_params": per_seed[0]["num_params"],
            "compression_vs_resnet50": per_seed[0]["compression_vs_resnet50"],
            "macs": per_seed[0]["macs"],
            "effective_depth_train": per_seed[0]["effective_depth_train"],
            "effective_depth_eval": per_seed[0]["effective_depth_eval"],
            "test_auc_mean": v5_raw_mean,
            "test_tta_auc_mean": v5_tta_mean,
            "test_tta_auc_std": v5_tta_std,
            "test_tta_acc_mean": v5_acc_mean,
            "per_seed": per_seed,
        },
        "v4_unrolled_test_tta_auc": v4_tta_mean,
        "delta_v5_vs_v4": (v5_tta_mean - v4_tta_mean) if v4_tta_mean is not None else None,
        "best_matched_baseline_test_tta_auc": best_baseline_mean,
        "beats_all_matched_baselines": (
            bool(v5_tta_mean > best_baseline_mean) if best_baseline_mean is not None else None
        ),
        "official_medmnist_best": official_best,
        "beats_official_medmnist_best": (
            bool(v5_tta_mean > float(official_best["auc"])) if official_best else None
        ),
        "literature_sota_2025": lit_sota,
        "beats_literature_sota_2025": (
            bool(v5_tta_mean > float(lit_sota["auc"])) if lit_sota else None
        ),
        "timestamp": datetime.now().isoformat(),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"v5_vs_v4_race_{dataset.name}_{tier}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Zenith Frontier v5 Looped vs v4 Head-to-Head Racer")
    parser.add_argument("--dataset", type=str, default="dermamnist")
    parser.add_argument("--tier", choices=["nano", "micro", "tiny"], default="micro")
    parser.add_argument("--loops", type=str, default="2-3-4", help="Stage loops k1-k2-k3")
    parser.add_argument("--extra_loops", type=int, default=2, help="Test-time extra loops")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--results_dir", type=str, default="benchmarks/medmnist_2d/frontier_results")
    args = parser.parse_args()

    stage_loops = tuple(int(x) for x in args.loops.split("-"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = VRAMMedMNISTDataset.from_medmnist(args.dataset, device=device)
    ds_dir = os.path.join(args.results_dir, args.dataset)

    v4_ablation = None
    ablation_path = os.path.join(ds_dir, f"ablation_{args.dataset}_{args.tier}.json")
    if os.path.isfile(ablation_path):
        with open(ablation_path, "r", encoding="utf-8") as f:
            v4_ablation = json.load(f)

    genome = None
    overrides: Dict = {}
    hpo_path = os.path.join(ds_dir, f"hpo_best_{args.dataset}_{args.tier}.json")
    if os.path.isfile(hpo_path):
        with open(hpo_path, "r", encoding="utf-8") as f:
            hpo = json.load(f)
        overrides = dict(hpo.get("best_params", {}))
        if hpo.get("best_genome_dict"):
            genome = FrontierCellGenome.from_dict(hpo["best_genome_dict"])
    if genome is None and v4_ablation and v4_ablation.get("champion_genome"):
        genome = FrontierCellGenome.from_dict(v4_ablation["champion_genome"])
    if genome is None:
        genome = FrontierCellGenome.preset("hybrid")

    res = run_v5_head_to_head(
        dataset=ds,
        genome=genome,
        tier=args.tier,
        stage_loops=stage_loops,
        test_extra_loops=args.extra_loops,
        seeds=args.seeds,
        epochs=args.epochs,
        train_cfg_overrides=overrides,
        v4_ablation_report=v4_ablation,
        output_dir=ds_dir,
    )
    v5 = res["v5_looped"]
    print(
        f"🏁 v5 LOOPED [{args.dataset} | {args.tier}] "
        f"Params={v5['num_params']:,} (dim={v5['base_dim']}, depth={v5['effective_depth_train']}→{v5['effective_depth_eval']}) | "
        f"TEST TTA AUC={v5['test_tta_auc_mean']:.4f}±{v5['test_tta_auc_std']:.4f} | "
        f"Δ vs v4={res['delta_v5_vs_v4'] if res['delta_v5_vs_v4'] is not None else 'N/A'} | "
        f"Beats MedMNIST Best={res['beats_official_medmnist_best']} | "
        f"Beats 2025 SOTA={res['beats_literature_sota_2025']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
