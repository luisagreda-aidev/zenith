#!/usr/bin/env python3
"""
Reproducible local Phase A quantitative analysis for:
  - H1: Seed & cross-family selection optimism across all 12 MedMNIST+ datasets x 3 families
  - H3: Pooled, within-dataset, and pairwise Spearman correlation (best_val_auc vs test AUC)
  - H5: Protocol-matched single-model no-TTA (test_raw_auc) vs TTA vs MedViTV2-L vs Doerrich native 224x224
  - H7: Existing OOD report split into DomainRand-seen (3) vs unseen (1) corruptions
  - H10: Exact Lean 4 declaration count reconciliation & Verification.lean #print axioms audit

Writes verified JSON output to `benchmarks/medmnist_2d/rigor_audit/h1_h3_h5_h7_h10_local.json`.
NEVER modifies `benchmarks/medmnist_2d/frontier_results/`.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FR = REPO_ROOT / "benchmarks/medmnist_2d/frontier_results"
OUT_PATH = REPO_ROOT / "benchmarks/medmnist_2d/rigor_audit/h1_h3_h5_h7_h10_local.json"

DATASETS = [
    "bloodmnist", "dermamnist", "retinamnist", "pneumoniamnist", "breastmnist", "organamnist",
    "organcmnist", "organsmnist", "pathmnist", "octmnist", "chestmnist", "tissuemnist",
]
FAMILIES = [
    ("zenith_v5_297k", "multigrid"),
    ("convnext_mf_251k", "ablation_convnext_mf"),
    ("zenith_v55_1m2_dr", "v55_1m2"),
]

# Verified directly from arXiv:2502.13693 Table 5 (p. 14)
MEDVITV2L_TABLE5 = {
    "pathmnist":      {"auc": 0.999, "acc": 97.7},
    "chestmnist":     {"auc": 0.823, "acc": 96.7},
    "dermamnist":     {"auc": 0.950, "acc": 81.7},
    "octmnist":       {"auc": 0.996, "acc": 95.2},
    "pneumoniamnist": {"auc": 0.997, "acc": 97.3},
    "retinamnist":    {"auc": 0.785, "acc": 57.8},
    "breastmnist":    {"auc": 0.953, "acc": 91.0},
    "bloodmnist":     {"auc": 0.999, "acc": 98.7},
    "tissuemnist":    {"auc": 0.943, "acc": 71.6},
    "organamnist":    {"auc": 0.999, "acc": 97.3},
    "organcmnist":    {"auc": 0.999, "acc": 96.1},
    "organsmnist":    {"auc": 0.987, "acc": 85.1},
}

# Verified directly from Doerrich et al. (arXiv:2404.15786v3, Scientific Reports 2025, Tables S1-S12, pp. 19-30)
DOERRICH_NATIVE224 = {
    "bloodmnist":     {"r18": 0.9992, "dn121": 0.9995, "vitb": 0.9993, "best_model": "VGG16 (E2E)", "best_auc": 0.9995},
    "breastmnist":    {"r18": 0.8994, "dn121": 0.8967, "vitb": 0.8618, "best_model": "AlexNet (E2E)", "best_auc": 0.9386},
    "chestmnist":     {"r18": 0.7896, "dn121": 0.8222, "vitb": 0.8008, "best_model": "DenseNet-121 (E2E)", "best_auc": 0.8222},
    "dermamnist":     {"r18": 0.9527, "dn121": 0.9626, "vitb": 0.9628, "best_model": "DINO ViT-B/16 (LP)", "best_auc": 0.9683},
    "octmnist":       {"r18": 0.9881, "dn121": 0.9926, "vitb": 0.9912, "best_model": "DenseNet-121 (E2E)", "best_auc": 0.9926},
    "organamnist":    {"r18": 0.9970, "dn121": 0.9984, "vitb": 0.9991, "best_model": "ViT-B/16 (E2E)", "best_auc": 0.9991},
    "organcmnist":    {"r18": 0.9961, "dn121": 0.9967, "vitb": 0.9978, "best_model": "ViT-B/16 (E2E)", "best_auc": 0.9978},
    "organsmnist":    {"r18": 0.9786, "dn121": 0.9811, "vitb": 0.9831, "best_model": "DINO ViT-B/16 (E2E)", "best_auc": 0.9833},
    "pathmnist":      {"r18": 0.9930, "dn121": 0.9979, "vitb": 0.9964, "best_model": "DenseNet-121 (E2E)", "best_auc": 0.9979},
    "pneumoniamnist": {"r18": 0.9804, "dn121": 0.9741, "vitb": 0.9633, "best_model": "DINO ViT-B/16 (LP)", "best_auc": 0.9892},
    "retinamnist":    {"r18": 0.8316, "dn121": 0.8290, "vitb": 0.7858, "best_model": "VGG16 (E2E)", "best_auc": 0.8782},
    "tissuemnist":    {"r18": 0.9357, "dn121": 0.9525, "vitb": 0.9484, "best_model": "DenseNet-121 (E2E)", "best_auc": 0.9525},
}


def main() -> None:
    commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()

    # H1 & H3
    h1_rows: List[Dict[str, Any]] = []
    h1_cross: List[Dict[str, Any]] = []
    per_ds_runs: Dict[str, List[Dict[str, Any]]] = {ds: [] for ds in DATASETS}
    all_val, all_tta, all_raw = [], [], []

    for ds in DATASETS:
        for fam_id, sub in FAMILIES:
            r = json.loads((FR / sub / f"{ds}_report.json").read_text(encoding="utf-8"))
            seeds = r["per_seed"]
            for s in seeds:
                all_val.append(float(s["best_val_auc"]))
                all_tta.append(float(s["test_tta_auc"]))
                all_raw.append(float(s["test_raw_auc"]))
                per_ds_runs[ds].append({
                    "family": fam_id,
                    "seed": int(s["seed"]),
                    "best_val_auc": float(s["best_val_auc"]),
                    "test_raw_auc": float(s["test_raw_auc"]),
                    "test_tta_auc": float(s["test_tta_auc"]),
                    "test_raw_acc": float(s["test_raw_acc"]),
                    "test_tta_acc": float(s["test_tta_acc"]),
                    "selected_tta": str(s["selected_tta"]),
                })
            by_val = max(seeds, key=lambda x: (float(x["best_val_auc"]), -int(x["seed"])))
            by_test = max(seeds, key=lambda x: (float(x["test_tta_auc"]), -int(x["seed"])))
            h1_rows.append({
                "dataset": ds,
                "family": fam_id,
                "n_seeds": len(seeds),
                "mean_val_auc": round(float(np.mean([float(x["best_val_auc"]) for x in seeds])), 4),
                "seed_by_val": int(by_val["seed"]),
                "val_of_val_seed": float(by_val["best_val_auc"]),
                "test_tta_of_val_seed": float(by_val["test_tta_auc"]),
                "test_raw_of_val_seed": float(by_val["test_raw_auc"]),
                "seed_by_test": int(by_test["seed"]),
                "val_of_test_seed": float(by_test["best_val_auc"]),
                "test_tta_of_test_seed": float(by_test["test_tta_auc"]),
                "test_raw_of_test_seed": float(by_test["test_raw_auc"]),
                "optimism_tta": round(float(by_test["test_tta_auc"]) - float(by_val["test_tta_auc"]), 4),
                "optimism_raw": round(float(by_test["test_raw_auc"]) - float(by_val["test_raw_auc"]), 4),
                "mean_raw_auc": round(float(np.mean([float(x["test_raw_auc"]) for x in seeds])), 4),
                "std_raw_auc": round(float(np.std([float(x["test_raw_auc"]) for x in seeds])), 4),
                "mean_tta_auc": round(float(np.mean([float(x["test_tta_auc"]) for x in seeds])), 4),
                "std_tta_auc": round(float(np.std([float(x["test_tta_auc"]) for x in seeds])), 4),
            })

        fam_rows = [row for row in h1_rows if row["dataset"] == ds]
        best_fam_c1 = max(fam_rows, key=lambda x: x["mean_val_auc"])
        best_test_overall = max(per_ds_runs[ds], key=lambda x: x["test_tta_auc"])
        h1_cross.append({
            "dataset": ds,
            "by_test_family": best_test_overall["family"],
            "by_test_seed": best_test_overall["seed"],
            "by_test_tta_auc": best_test_overall["test_tta_auc"],
            "by_val_c1_family": best_fam_c1["family"],
            "by_val_c1_seed": best_fam_c1["seed_by_val"],
            "by_val_c1_tta_auc": best_fam_c1["test_tta_of_val_seed"],
            "by_val_c1_raw_auc": best_fam_c1["test_raw_of_val_seed"],
            "optimism_cross_tta": round(best_test_overall["test_tta_auc"] - best_fam_c1["test_tta_of_val_seed"], 4),
            "family_changed": best_test_overall["family"] != best_fam_c1["family"],
        })

    rho_pool_tta, p_pool_tta = spearmanr(all_val, all_tta)
    rho_pool_raw, p_pool_raw = spearmanr(all_val, all_raw)
    within_ds = []
    for ds in DATASETS:
        runs = per_ds_runs[ds]
        vs = [x["best_val_auc"] for x in runs]
        ts = [x["test_tta_auc"] for x in runs]
        tr = [x["test_raw_auc"] for x in runs]
        if len(set(vs)) <= 1:
            within_ds.append({"dataset": ds, "n": len(runs), "rho_tta": None, "p_tta": None, "rho_raw": None, "note": "constant_val_auc"})
        else:
            rt, pt = spearmanr(vs, ts)
            rr, pr = spearmanr(vs, tr)
            within_ds.append({"dataset": ds, "n": len(runs), "rho_tta": round(float(rt), 4), "p_tta": round(float(pt), 4), "rho_raw": round(float(rr), 4), "p_raw": round(float(pr), 4)})

    concordant, total_pairs = 0, 0
    for ds in DATASETS:
        for fam_id, _ in FAMILIES:
            runs = [x for x in per_ds_runs[ds] if x["family"] == fam_id]
            for i in range(len(runs)):
                for j in range(i + 1, len(runs)):
                    dv = runs[i]["best_val_auc"] - runs[j]["best_val_auc"]
                    dt = runs[i]["test_tta_auc"] - runs[j]["test_tta_auc"]
                    if dv != 0 and dt != 0:
                        total_pairs += 1
                        if dv * dt > 0:
                            concordant += 1

    # H5 summary: raw vs tta 12-ds means
    h5_means = {}
    for fam_id, _ in FAMILIES:
        rows = [r for r in h1_rows if r["family"] == fam_id]
        h5_means[fam_id] = {
            "mean_raw_auc": round(float(np.mean([r["mean_raw_auc"] for r in rows])), 4),
            "mean_tta_auc": round(float(np.mean([r["mean_tta_auc"] for r in rows])), 4),
            "wins_raw_vs_doerrich_r18": sum(1 for r in rows if r["mean_raw_auc"] > DOERRICH_NATIVE224[r["dataset"]]["r18"]),
            "wins_raw_vs_doerrich_dn121": sum(1 for r in rows if r["mean_raw_auc"] > DOERRICH_NATIVE224[r["dataset"]]["dn121"]),
            "wins_raw_vs_medvitv2l": sum(1 for r in rows if r["mean_raw_auc"] >= MEDVITV2L_TABLE5[r["dataset"]]["auc"]),
        }

    # H7 existing OOD split
    ood = json.loads((FR / "superpaper/ood_calibration_report.json").read_text(encoding="utf-8"))
    seen_m = ["gamma_shift", "stain_shift", "sensor_noise"]
    unseen_m = ["optical_blur"]
    h7_existing = {}
    for mname, dmap in ood["results"].items():
        clean = [v["clean"]["auc"] for v in dmap.values()]
        s_drop = [v["clean"]["auc"] - float(np.mean([v[k]["auc"] for k in seen_m])) for v in dmap.values()]
        u_drop = [v["clean"]["auc"] - float(np.mean([v[k]["auc"] for k in unseen_m])) for v in dmap.values()]
        ece = [v["clean"]["ece"] for v in dmap.values()]
        h7_existing[mname] = {
            "mean_clean_auc": round(float(np.mean(clean)), 4),
            "mean_clean_ece": round(float(np.mean(ece)), 4),
            "mean_seen_drop_3": round(float(np.mean(s_drop)), 4),
            "mean_unseen_blur_drop_1": round(float(np.mean(u_drop)), 4),
        }

    # H10 static Lean 4 reconciliation
    lean_dir = REPO_ROOT / "formal_lean/ZenithMath"
    lean_counts = {}
    tot_pub, tot_priv, tot_sorry = 0, 0, 0
    for p in sorted(lean_dir.glob("*.lean")):
        txt = p.read_text(encoding="utf-8")
        pub = re.findall(r"(?m)^theorem\s+([A-Za-z0-9_']+)", txt)
        priv = re.findall(r"(?m)^private\s+theorem\s+([A-Za-z0-9_']+)", txt)
        cleaned = re.sub(r"/-.*?-/", "", re.sub(r"--.*", "", txt), flags=re.S)
        sorries = re.findall(r"\bsorry\b", cleaned)
        p_ax = re.findall(r"(?m)^#print\s+axioms\s+([A-Za-z0-9_.']+)", txt)
        tot_pub += len(pub)
        tot_priv += len(priv)
        tot_sorry += len(sorries)
        lean_counts[p.name] = {
            "public_theorems": len(pub),
            "private_theorems": len(priv),
            "print_axioms": len(p_ax),
            "sorry_in_code": len(sorries),
        }

    out = {
        "provenance": {
            "command": " ".join(sys.argv),
            "git_commit": commit,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "h1_within_family_36": h1_rows,
        "h1_cross_family_12": h1_cross,
        "h1_aggregates": {
            "seed_changed_within_family": f"{sum(1 for r in h1_rows if r['seed_by_val'] != r['seed_by_test'])}/36",
            "mean_within_family_optimism_tta": round(float(np.mean([r["optimism_tta"] for r in h1_rows])), 4),
            "max_within_family_optimism_tta": round(float(np.max([r["optimism_tta"] for r in h1_rows])), 4),
            "cross_family_changed_c1": f"{sum(1 for r in h1_cross if r['family_changed'])}/12",
            "mean_cross_family_optimism_tta": round(float(np.mean([r["optimism_cross_tta"] for r in h1_cross])), 4),
            "max_cross_family_optimism_tta": round(float(np.max([r["optimism_cross_tta"] for r in h1_cross])), 4),
        },
        "h3_spearman": {
            "n_runs": len(all_val),
            "pooled_val_vs_test_tta_rho": round(float(rho_pool_tta), 4),
            "pooled_val_vs_test_tta_p": float(f"{p_pool_tta:.3e}"),
            "pooled_val_vs_test_raw_rho": round(float(rho_pool_raw), 4),
            "within_dataset_mean_rho_tta": round(float(np.mean([x["rho_tta"] for x in within_ds if x["rho_tta"] is not None])), 4),
            "within_dataset_median_rho_tta": round(float(np.median([x["rho_tta"] for x in within_ds if x["rho_tta"] is not None])), 4),
            "within_family_seed_concordance": f"{concordant}/{total_pairs} ({100.0*concordant/max(total_pairs,1):.1f}%)",
            "within_dataset": within_ds,
        },
        "h5_raw_vs_references": {
            "our_families": h5_means,
            "doerrich_native224_means": {
                "ResNet-18": round(float(np.mean([v["r18"] for v in DOERRICH_NATIVE224.values()])), 4),
                "DenseNet-121": round(float(np.mean([v["dn121"] for v in DOERRICH_NATIVE224.values()])), 4),
                "ViT-B/16": round(float(np.mean([v["vitb"] for v in DOERRICH_NATIVE224.values()])), 4),
                "Best-of-Doerrich": round(float(np.mean([v["best_auc"] for v in DOERRICH_NATIVE224.values()])), 4),
            },
            "medvitv2l_table5_mean_auc": round(float(np.mean([v["auc"] for v in MEDVITV2L_TABLE5.values()])), 4),
            "medvitv2l_table5_mean_acc": round(float(np.mean([v["acc"] for v in MEDVITV2L_TABLE5.values()])), 2),
        },
        "h7_existing_seen_vs_unseen": h7_existing,
        "h10_static_lean4": {
            "total_public_theorems": tot_pub,
            "total_private_theorems": tot_priv,
            "total_all_theorems": tot_pub + tot_priv,
            "verification_print_axioms_count": lean_counts["Verification.lean"]["print_axioms"],
            "total_sorry_in_code": tot_sorry,
            "by_file": lean_counts,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Wrote verified local Phase A analysis -> {OUT_PATH}")
    print(json.dumps({"h1": out["h1_aggregates"], "h5": out["h5_raw_vs_references"]["our_families"], "h7": out["h7_existing_seen_vs_unseen"]}, indent=2))


if __name__ == "__main__":
    main()
