"""
Zenith Frontier v3 — MAP-Elites Bilevel Discovery & Anti-Self-Deception Ablation Gate
=====================================================================================
1. Maintains a 2D Quality-Diversity MAP-Elites archive indexed by:
       (parameter_tier ∈ {nano, micro, tiny}, frontier_family ∈ {pde, fast_weight, algebraic, spectral, hybrid})
2. Outer loop evolves typed DAG `FrontierCellGenome`s via semantic mutation & crossover.
3. Inner loop calibrates EVERY candidate strictly within `PARAM_TIERS[tier]` and trains
   continuous weights on VRAM-resident MedMNIST2D datasets using `FrontierTrainer`.
4. Anti-Self-Deception Ablation Gate compares any discovered winner against strong modern
   matched-parameter baselines (`ConvNeXtMicro`, `MBConvSE`, `StarNetMicro`) under the
   EXACT same parameter tier, training recipe, and multi-seed held-out `test` split.
"""

import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from zenith_core.frontier.architectures import (
    PARAM_TIERS,
    build_baseline_model,
    build_frontier_model,
)
from zenith_core.frontier.cell_genome import FrontierCellGenome, compile_cell_to_python
from zenith_core.frontier.primitives import FRONTIER_FAMILIES

if TYPE_CHECKING:
    from benchmarks.medmnist_2d.frontier_rtx6000.trainer import TrainConfig
    from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import VRAMMedMNISTDataset


@dataclass
class ArchiveCell:
    tier: str
    family: str
    fingerprint: str
    genome_dict: Dict
    description: str
    val_auc: float
    val_acc: float
    num_params: int
    compression_vs_resnet50: float
    macs: int
    generation: int


class MAPElitesArchive:
    """2D Quality-Diversity archive indexed by `(tier, family)`."""

    def __init__(self):
        self.cells: Dict[Tuple[str, str], ArchiveCell] = {}

    def try_insert(self, candidate: ArchiveCell) -> bool:
        key = (candidate.tier, candidate.family)
        existing = self.cells.get(key)
        if existing is None or candidate.val_auc > existing.val_auc:
            self.cells[key] = candidate
            return True
        return False

    def sample_parent(self, tier: Optional[str] = None, rng: Optional[random.Random] = None) -> ArchiveCell:
        r = rng or random
        pool = [c for c in self.cells.values() if tier is None or c.tier == tier]
        if not pool:
            pool = list(self.cells.values())
        if not pool:
            raise RuntimeError("MAP-Elites archive is empty")
        # Soft tournament of 2 favoring higher val_auc while preserving diversity
        if len(pool) >= 2:
            a, b = r.sample(pool, 2)
            return a if a.val_auc >= b.val_auc else b
        return pool[0]

    def leaderboard(self, tier: Optional[str] = None) -> List[ArchiveCell]:
        items = [c for c in self.cells.values() if tier is None or c.tier == tier]
        items.sort(key=lambda c: c.val_auc, reverse=True)
        return items

    def save(self, path: str):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "updated": datetime.now().isoformat(),
            "num_niches_filled": len(self.cells),
            "cells": [asdict(c) for c in self.leaderboard()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "MAPElitesArchive":
        archive = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("cells", []):
            archive.try_insert(ArchiveCell(**item))
        return archive


class FrontierDiscoveryEngine:
    """Bilevel MAP-Elites Frontier Neural Cell Discovery + Strict Ablation Gate."""

    def __init__(
        self,
        dataset: "VRAMMedMNISTDataset",
        tiers: Sequence[str] = ("nano", "micro", "tiny"),
        seed: int = 42,
    ):
        for t in tiers:
            if t not in PARAM_TIERS:
                raise ValueError(f"Invalid tier '{t}'. Available: {list(PARAM_TIERS.keys())}")
        self.dataset = dataset
        self.tiers = tuple(tiers)
        self.rng = random.Random(seed)
        self.archive = MAPElitesArchive()
        self.evaluated_fingerprints: set = set()
        self.history: List[Dict] = []

    def _evaluate_genome(
        self,
        genome: FrontierCellGenome,
        tier: str,
        train_cfg: "TrainConfig",
        generation: int,
        live_status_dir: Optional[str] = None,
    ) -> ArchiveCell:
        from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer

        stage_depths = (1, 1, 1) if tier == "nano" else (1, 2, 1) if tier == "micro" else (1, 2, 2)
        model, _dim, n_params = build_frontier_model(
            in_channels=self.dataset.n_channels,
            num_classes=self.dataset.n_classes,
            genome=genome,
            tier=tier,
            stage_depths=stage_depths,
        )
        trainer = FrontierTrainer(model, self.dataset, train_cfg)
        val_curve: List[float] = []

        def _on_ep(ep: int, v_auc: float):
            if live_status_dir is None:
                return
            val_curve.append(round(float(v_auc), 5))
            top = self.archive.leaderboard(tier=tier)
            best_auc = max([v_auc] + ([top[0].val_auc] if top else []))
            path = os.path.join(live_status_dir, f"live_status_{self.dataset.name}_{tier}.json")
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "phase": f"discover_g{generation}",
                        "epoch": ep + 1,
                        "total_epochs": train_cfg.epochs,
                        "trial": len(self.history),
                        "family": genome.family_signature(),
                        "dag": genome.describe(),
                        "num_params": n_params,
                        "compression_vs_resnet50": round(25_557_032 / max(n_params, 1), 2),
                        "val_auc": float(v_auc),
                        "best_val_auc": float(best_auc),
                        "val_curve": val_curve[-60:],
                        "updated_at": datetime.now().strftime("%H:%M:%S"),
                    },
                    f,
                )
            os.replace(tmp, path)

        metrics = trainer.fit(
            epoch_callback=_on_ep if live_status_dir is not None else None,
            eval_test=False,  # NEVER touch `test` during search!
        )

        cell = ArchiveCell(
            tier=tier,
            family=genome.family_signature(),
            fingerprint=genome.fingerprint(),
            genome_dict=genome.to_dict(),
            description=genome.describe(),
            val_auc=float(metrics["val_auc"]),
            val_acc=float(metrics["val_acc"]),
            num_params=int(metrics["num_params"]),
            compression_vs_resnet50=float(metrics["compression_vs_resnet50"]),
            macs=int(metrics["macs"]),
            generation=generation,
        )
        improved = self.archive.try_insert(cell)
        self.evaluated_fingerprints.add((tier, cell.fingerprint))
        self.history.append(
            {
                "generation": generation,
                "tier": tier,
                "family": cell.family,
                "val_auc": cell.val_auc,
                "val_acc": cell.val_acc,
                "num_params": cell.num_params,
                "improved_niche": improved,
                "description": cell.description,
            }
        )
        return cell

    def discover(
        self,
        generations: int = 4,
        offspring_per_gen: int = 4,
        inner_epochs: int = 12,
        batch_size: int = 256,
        lr: float = 2e-3,
        eval_every: int = 1,
        use_compile: bool = False,
        verbose: bool = True,
        live_status_dir: Optional[str] = None,
        archive_save_path: Optional[str] = None,
    ) -> MAPElitesArchive:
        """
        Generation 0: seeds all 7 mathematical frontier presets across requested tiers.
        Generations 1..G: evolves DAG offspring via mutation & cross-family crossover.
        """
        from benchmarks.medmnist_2d.frontier_rtx6000.trainer import TrainConfig

        inner_cfg = TrainConfig(
            epochs=inner_epochs,
            batch_size=batch_size,
            lr=lr,
            warmup_epochs=min(2, max(inner_epochs // 4, 1)),
            eval_every=eval_every,
            use_compile=use_compile,
            seed=self.rng.randint(1, 10_000),
        )

        # Gen 0: Seed all frontier niches per tier
        for tier in self.tiers:
            for fam in FRONTIER_FAMILIES:
                genome = FrontierCellGenome.preset(fam)
                cell = self._evaluate_genome(
                    genome, tier, inner_cfg, generation=0, live_status_dir=live_status_dir
                )
                if archive_save_path:
                    self.archive.save(archive_save_path)
                if verbose:
                    print(
                        f"[Gen 0 | {tier:5s} | {cell.family:11s}] "
                        f"Val AUC={cell.val_auc:.4f} | Params={cell.num_params:,} "
                        f"({cell.compression_vs_resnet50}x < R50)",
                        flush=True,
                    )

        # Generations 1..G: MAP-Elites evolution
        for gen in range(1, generations + 1):
            for tier in self.tiers:
                for _ in range(offspring_per_gen):
                    p1 = FrontierCellGenome.from_dict(self.archive.sample_parent(tier, self.rng).genome_dict)
                    if self.rng.random() < 0.5 and len(self.archive.cells) >= 2:
                        p2 = FrontierCellGenome.from_dict(
                            self.archive.sample_parent(tier, self.rng).genome_dict
                        )
                        child = p1.crossover(p2, rng=self.rng).mutate(rng=self.rng)
                    else:
                        child = p1.mutate(rng=self.rng)

                    if (tier, child.fingerprint()) in self.evaluated_fingerprints:
                        child = FrontierCellGenome.random(rng=self.rng)

                    cell = self._evaluate_genome(
                        child, tier, inner_cfg, generation=gen, live_status_dir=live_status_dir
                    )
                    if archive_save_path:
                        self.archive.save(archive_save_path)
                    if verbose:
                        print(
                            f"[Gen {gen} | {tier:5s} | {cell.family:11s}] "
                            f"Val AUC={cell.val_auc:.4f} | Params={cell.num_params:,} | {cell.description}",
                            flush=True,
                        )

        return self.archive

    def run_ablation_gate(
        self,
        champion_genome: FrontierCellGenome,
        tier: str = "micro",
        seeds: Sequence[int] = (42, 43, 44),
        epochs: int = 40,
        batch_size: int = 256,
        lr: float = 2e-3,
        baselines: Sequence[str] = ("convnext_micro", "mbconv_se", "starnet_micro"),
        export_dir: Optional[str] = None,
        use_compile: bool = False,
        stage_depths: Optional[Sequence[int]] = None,
        drop_path_rate: float = 0.1,
        dropout: float = 0.15,
        train_cfg_base: Optional["TrainConfig"] = None,
        live_status_dir: Optional[str] = None,
    ) -> Dict:
        """
        Anti-Self-Deception Ablation Gate:
        Benchmarks `champion_genome` against strong modern matched-param baselines
        under the EXACT same tier ceiling, training config, and multi-seed held-out `test` split.
        """
        from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer, TrainConfig
        from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import MEDMNIST2D_OFFICIAL_RESNET50

        if stage_depths is None:
            stage_depths = (1, 1, 1) if tier == "nano" else (1, 2, 1) if tier == "micro" else (1, 2, 2)

        def _make_cfg(seed_val: int) -> TrainConfig:
            if train_cfg_base is not None:
                d = asdict(train_cfg_base)
                d["epochs"] = epochs
                d["use_compile"] = use_compile
                d["seed"] = int(seed_val)
                return TrainConfig(**d)
            return TrainConfig(
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                use_compile=use_compile,
                seed=int(seed_val),
            )

        def _eval_family(name: str, builder):
            per_seed = []
            for s in seeds:
                cfg = _make_cfg(int(s))
                model, dim, params = builder()
                trainer = FrontierTrainer(model, self.dataset, cfg)
                val_curve: List[float] = []

                def _on_ablate_ep(
                    ep: int,
                    v_auc: float,
                    mname=name,
                    seed_i=int(s),
                    n_p=params,
                    vc=val_curve,
                ):
                    if live_status_dir is None:
                        return
                    vc.append(round(float(v_auc), 5))
                    path = os.path.join(live_status_dir, f"live_status_{self.dataset.name}_{tier}.json")
                    tmp = f"{path}.{os.getpid()}.tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "phase": f"ablate:{mname}(s{seed_i})",
                                "epoch": ep + 1,
                                "total_epochs": epochs,
                                "current_model": mname,
                                "family": champion_genome.family_signature(),
                                "dag": champion_genome.describe(),
                                "num_params": n_p,
                                "compression_vs_resnet50": round(25_557_032 / max(n_p, 1), 2),
                                "val_auc": float(v_auc),
                                "best_val_auc": float(max(vc)),
                                "val_curve": vc[-60:],
                                "updated_at": datetime.now().strftime("%H:%M:%S"),
                            },
                            f,
                        )
                    os.replace(tmp, path)

                res = trainer.fit(
                    epoch_callback=_on_ablate_ep if live_status_dir is not None else None,
                    eval_test=True,
                )
                res["seed"] = int(s)
                res["base_dim"] = int(dim)
                res["params"] = int(params)
                per_seed.append(res)

            test_aucs = [r["test_auc"] for r in per_seed]
            tta_aucs = [r["test_tta_auc"] for r in per_seed]
            tta_accs = [r["test_tta_acc"] for r in per_seed]
            return {
                "model_name": name,
                "tier": tier,
                "num_params": per_seed[0]["num_params"],
                "compression_vs_resnet50": per_seed[0]["compression_vs_resnet50"],
                "macs": per_seed[0]["macs"],
                "test_auc_mean": float(np.mean(test_aucs)),
                "test_auc_std": float(np.std(test_aucs)),
                "test_tta_auc_mean": float(np.mean(tta_aucs)),
                "test_tta_auc_std": float(np.std(tta_aucs)),
                "test_tta_acc_mean": float(np.mean(tta_accs)),
                "test_tta_acc_std": float(np.std(tta_accs)),
                "per_seed": per_seed,
            }

        frontier_summary = _eval_family(
            f"ZenithFrontier_{champion_genome.family_signature()}",
            lambda: build_frontier_model(
                self.dataset.n_channels,
                self.dataset.n_classes,
                champion_genome,
                tier=tier,
                stage_depths=stage_depths,
                drop_path_rate=drop_path_rate,
                dropout=dropout,
            ),
        )

        baseline_summaries = {}
        for bname in baselines:
            baseline_summaries[bname] = _eval_family(
                bname,
                lambda b=bname: build_baseline_model(
                    b,
                    self.dataset.n_channels,
                    self.dataset.n_classes,
                    tier=tier,
                    stage_depths=stage_depths,
                    drop_path_rate=drop_path_rate,
                    dropout=dropout,
                ),
            )

        best_baseline_auc = max(
            (b["test_tta_auc_mean"] for b in baseline_summaries.values()), default=0.0
        )
        delta_vs_best_baseline = frontier_summary["test_tta_auc_mean"] - best_baseline_auc

        official = MEDMNIST2D_OFFICIAL_RESNET50.get(self.dataset.name)
        beats_official = (
            bool(frontier_summary["test_tta_auc_mean"] > official["auc"]) if official else None
        )

        report = {
            "dataset": self.dataset.name,
            "tier": tier,
            "tier_param_cap": PARAM_TIERS[tier],
            "champion_family": champion_genome.family_signature(),
            "champion_fingerprint": champion_genome.fingerprint(),
            "champion_dag": champion_genome.describe(),
            "champion_genome": champion_genome.to_dict(),
            "frontier": frontier_summary,
            "baselines": baseline_summaries,
            "delta_auc_vs_best_matched_baseline": float(delta_vs_best_baseline),
            "beats_all_matched_baselines": bool(delta_vs_best_baseline > 0.0),
            "official_resnet50": official,
            "beats_official_resnet50": beats_official,
            "timestamp": datetime.now().isoformat(),
        }

        if export_dir is not None:
            os.makedirs(export_dir, exist_ok=True)
            with open(os.path.join(export_dir, f"ablation_{self.dataset.name}_{tier}.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            cell_py = compile_cell_to_python(
                champion_genome,
                class_name=f"ZenithFrontier_{self.dataset.name}_{tier}_{champion_genome.family_signature()}",
            )
            with open(os.path.join(export_dir, f"frontier_cell_{self.dataset.name}_{tier}.py"), "w", encoding="utf-8") as f:
                f.write(cell_py)

        return report
