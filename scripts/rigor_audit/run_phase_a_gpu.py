#!/usr/bin/env python3
"""
Phase A GPU Training Scientific Rigor Audit Runner on Colab L4:
  - H2 (`h2_variance`): 5x same-seed (s43) repeatability on breastmnist & retinamnist
    comparing (a) current nondet+compile vs (b) --deterministic mode.
  - H4 (`h4_probs_ci`): Fresh 3-seed (42, 43, 44) Phase 2 runs with saved per-seed
    `_test_probs.npz` (outside git) + 2,000-resample stratified bootstrap 95% CIs +
    paired bootstrap & DeLong tests (Zenith v5 vs ConvNeXt-MF vs Zenith v5.5) +
    strict H4 "beats" classification against published references (no-TTA primary!).
  - H3 (`h3_cv5`): Stratified 5-fold CV strictly on train+val (ZERO test access!)
    across breastmnist, retinamnist, pneumoniamnist, dermamnist to test family stability.
  - H8 (`h8_fewshot`): 5 stratified subsets x 3 seeds with matched val-only LR grid
    for Zenith v5 vs ConvNeXt-251K (scratch + MedFound) on dermamnist (1%, 5%, 10%)
    and octmnist (1%).

NEVER modifies `benchmarks/medmnist_2d/frontier_results/`.
All new JSONs go to `benchmarks/medmnist_2d/rigor_audit/`.
All `.npz` probability files stay outside git (`.npz` is gitignored).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.medmnist_2d.frontier_multigrid.finetune_assault import (  # noqa: E402
    adaptive_finetune_schedule,
    train_single_specialist,
)
from benchmarks.medmnist_2d.frontier_multigrid.multigrid_data import (  # noqa: E402
    MEDMNIST_224_BENCHMARKS,
    MedMNISTPlusDataset,
    apply_mixup_cutmix_gpu,
    augment_medical_gpu,
    compute_medmnist_metrics,
)
from benchmarks.medmnist_2d.frontier_multigrid.pretrain_medfound import (  # noqa: E402
    FusedModelEMA,
    deep_supervision_soft_loss,
)
from benchmarks.medmnist_2d.frontier_multigrid.superpaper_suite import (  # noqa: E402
    _build_specialist_from_ckpt,
    _eval_model_probs,
    _stratified_subset_indices,
)
from scripts.rigor_audit.bootstrap_ci import (  # noqa: E402
    beats_reference_rule,
    paired_bootstrap_auc_test,
    stratified_bootstrap_auc,
)
from scripts.rigor_audit.run_phase_a_fast import (  # noqa: E402
    ensure_medmnist_224,
    get_provenance,
    save_json,
)

# Native 224x224 End-to-End 3-seed mean AUCs from Doerrich et al. (arXiv:2404.15786v3, Tables S1-S12)
DOERRICH_NATIVE224 = {
    "bloodmnist":     {"r18": 0.9992, "dn121": 0.9995, "vitb": 0.9993, "best": 0.9995},
    "breastmnist":    {"r18": 0.8994, "dn121": 0.8967, "vitb": 0.8618, "best": 0.9386},
    "chestmnist":     {"r18": 0.7896, "dn121": 0.8222, "vitb": 0.8008, "best": 0.8222},
    "dermamnist":     {"r18": 0.9527, "dn121": 0.9626, "vitb": 0.9628, "best": 0.9683},
    "octmnist":       {"r18": 0.9881, "dn121": 0.9926, "vitb": 0.9912, "best": 0.9926},
    "organamnist":    {"r18": 0.9970, "dn121": 0.9984, "vitb": 0.9991, "best": 0.9991},
    "organcmnist":    {"r18": 0.9961, "dn121": 0.9967, "vitb": 0.9978, "best": 0.9978},
    "organsmnist":    {"r18": 0.9786, "dn121": 0.9811, "vitb": 0.9831, "best": 0.9833},
    "pathmnist":      {"r18": 0.9930, "dn121": 0.9979, "vitb": 0.9964, "best": 0.9979},
    "pneumoniamnist": {"r18": 0.9804, "dn121": 0.9741, "vitb": 0.9633, "best": 0.9892},
    "retinamnist":    {"r18": 0.8316, "dn121": 0.8290, "vitb": 0.7858, "best": 0.8782},
    "tissuemnist":    {"r18": 0.9357, "dn121": 0.9525, "vitb": 0.9484, "best": 0.9525},
}


def download_backbones(backbone_dir: Path) -> Dict[str, Path]:
    from huggingface_hub import hf_hub_download

    backbone_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "zenith_v5_297k": "pytorch/zenith_medfound_v5_297k.pt",
        "convnext_mf_251k": "pytorch/convnext_medfound_251k.pt",
        "zenith_v55_1m2_dr": "pytorch/zenith_medfound_v55_1m2_dr.pt",
    }
    return {
        k: Path(hf_hub_download(repo_id="luisagreda-aidev/zenith-medfound", filename=v, local_dir=str(backbone_dir)))
        for k, v in mapping.items()
    }


# =============================================================================
# H2: Same-seed 5x repeatability (nondet+compile vs --deterministic)
# =============================================================================
def run_h2_variance(data_root: Path, backbones: Dict[str, Path], out_dir: Path, work_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H2] SAME-SEED REPEATABILITY (5x NONDET+COMPILE vs 5x DETERMINISTIC)\n" + "=" * 84, flush=True)
    jobs = [
        ("breastmnist", "convnext_mf_251k", "convnext", False, 43, 0.0028),
        ("retinamnist", "zenith_v55_1m2_dr", "zenith", True, 43, 0.0057),
    ]
    out_path = out_dir / "h2_same_seed_variance.json"
    results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")).get("results", {}) if out_path.exists() else {}

    for ds, fam, arch, dr, seed, paper_between_std in jobs:
        ensure_medmnist_224(ds, data_root)
        ds_entry = results.setdefault(ds, {
            "family": fam,
            "seed": seed,
            "paper_between_seed_std": paper_between_std,
            "nondet_compile": [],
            "deterministic": [],
        })
        for mode in ("nondet_compile", "deterministic"):
            existing_runs = ds_entry.get(mode, [])
            for rep in range(len(existing_runs) + 1, 6):
                run_dir = work_dir / "h2_runs" / f"{ds}_{mode}_rep{rep}"
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable, "-u",
                    str(REPO_ROOT / "benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py"),
                    "--dataset", ds,
                    "--data_root", str(data_root),
                    "--foundation_ckpt", str(backbones[fam]),
                    "--output_dir", str(run_dir),
                    "--seeds", str(seed),
                    "--arch", arch,
                    "--save_probs",
                ]
                if dr:
                    cmd.append("--domain_rand")
                if mode == "nondet_compile":
                    cmd.append("--compile")
                else:
                    cmd.append("--deterministic")
                print(f"\n  [H2 | {ds} | {mode} | rep {rep}/5]", flush=True)
                subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
                rep_json = json.loads((run_dir / f"{ds}_report.json").read_text(encoding="utf-8"))
                s0 = rep_json["per_seed"][0]
                existing_runs.append({
                    "rep": rep,
                    "best_val_auc": s0["best_val_auc"],
                    "test_raw_auc": s0["test_raw_auc"],
                    "test_tta_auc": s0["test_tta_auc"],
                    "test_tta_acc": s0["test_tta_acc"],
                    "selected_tta": s0["selected_tta"],
                    "seconds": s0["seconds"],
                })
                ds_entry[mode] = existing_runs
                # Compute summary stats incrementally
                for m_key in ("nondet_compile", "deterministic"):
                    runs = ds_entry.get(m_key, [])
                    if runs:
                        ds_entry[f"{m_key}_summary"] = {
                            "n": len(runs),
                            "raw_mean": round(float(np.mean([r["test_raw_auc"] for r in runs])), 5),
                            "raw_std": round(float(np.std([r["test_raw_auc"] for r in runs], ddof=1 if len(runs) > 1 else 0)), 5),
                            "tta_mean": round(float(np.mean([r["test_tta_auc"] for r in runs])), 5),
                            "tta_std": round(float(np.std([r["test_tta_auc"] for r in runs], ddof=1 if len(runs) > 1 else 0)), 5),
                            "tta_range": round(float(max(r["test_tta_auc"] for r in runs) - min(r["test_tta_auc"] for r in runs)), 5),
                            "val_std": round(float(np.std([r["best_val_auc"] for r in runs], ddof=1 if len(runs) > 1 else 0)), 5),
                        }
                save_json(out_path, {"hypothesis": "H2_same_seed_variance", "provenance": get_provenance(), "results": results})
    return {"hypothesis": "H2_same_seed_variance", "results": results}


# =============================================================================
# H4: Fresh 3-seed saved probabilities + Stratified Bootstrap 95% CI + Paired DeLong/Bootstrap
# =============================================================================
def run_h4_probs_ci(
    data_root: Path,
    backbones: Dict[str, Path],
    out_dir: Path,
    work_dir: Path,
    datasets: List[str],
    n_resamples: int = 2000,
) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H4] PER-SEED PROBS + BOOTSTRAP 95% CI + PAIRED DELONG/BOOTSTRAP\n" + "=" * 84, flush=True)
    out_path = out_dir / "h4_bootstrap_ci.json"
    results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")).get("results", {}) if out_path.exists() else {}

    fam_cfgs = [
        ("convnext_mf_251k", "convnext", False),
        ("zenith_v5_297k", "zenith", False),
        ("zenith_v55_1m2_dr", "zenith", True),
    ]

    for ds in datasets:
        ensure_medmnist_224(ds, data_root)
        ds_out = results.setdefault(ds, {"families": {}, "paired_tests_raw": {}, "paired_tests_tta": {}})
        fam_raw_ens: Dict[str, np.ndarray] = {}
        fam_tta_ens: Dict[str, np.ndarray] = {}
        fam_valbest_raw: Dict[str, np.ndarray] = {}
        fam_valbest_tta: Dict[str, np.ndarray] = {}
        y_ref: Optional[np.ndarray] = None
        is_ml = False

        for fam, arch, dr in fam_cfgs:
            run_dir = work_dir / "h4_runs" / f"{ds}_{fam}"
            rep_file = run_dir / f"{ds}_report.json"
            if not rep_file.exists():
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable, "-u",
                    str(REPO_ROOT / "benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py"),
                    "--dataset", ds,
                    "--data_root", str(data_root),
                    "--foundation_ckpt", str(backbones[fam]),
                    "--output_dir", str(run_dir),
                    "--seeds", "42", "43", "44",
                    "--arch", arch,
                    "--compile",
                    "--save_probs",
                    "--save_ckpt",
                ]
                if dr:
                    cmd.append("--domain_rand")
                print(f"\n  [H4 | {ds} | {fam}] training 3 seeds + saving probs...", flush=True)
                subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

            rep = json.loads(rep_file.read_text(encoding="utf-8"))
            seeds = rep["per_seed"]
            # Strictly select seed by val ONLY!
            val_best = max(seeds, key=lambda x: (float(x["best_val_auc"]), -int(x["seed"])))
            raw_list, tta_list, per_seed_ci = [], [], []
            for s in seeds:
                npz = np.load(s["saved_probs"])
                rp = npz["raw_probs"]
                tp = npz["tta_probs"]
                yt = npz["targets"]
                is_ml = bool(npz["is_multilabel"].item())
                y_ref = yt
                raw_list.append(rp)
                tta_list.append(tp)
                ci_r = stratified_bootstrap_auc(rp, yt, is_ml, n_resamples=n_resamples, seed=2026)
                ci_t = stratified_bootstrap_auc(tp, yt, is_ml, n_resamples=n_resamples, seed=2026)
                per_seed_ci.append({
                    "seed": int(s["seed"]),
                    "best_val_auc": float(s["best_val_auc"]),
                    "raw": ci_r,
                    "tta": ci_t,
                })
                if int(s["seed"]) == int(val_best["seed"]):
                    fam_valbest_raw[fam] = rp
                    fam_valbest_tta[fam] = tp

            ens_r = np.mean(raw_list, axis=0)
            ens_t = np.mean(tta_list, axis=0)
            fam_raw_ens[fam] = ens_r
            fam_tta_ens[fam] = ens_t
            assert y_ref is not None
            ci_val_r = stratified_bootstrap_auc(fam_valbest_raw[fam], y_ref, is_ml, n_resamples=n_resamples, seed=2026)
            ci_val_t = stratified_bootstrap_auc(fam_valbest_tta[fam], y_ref, is_ml, n_resamples=n_resamples, seed=2026)
            ci_ens_r = stratified_bootstrap_auc(ens_r, y_ref, is_ml, n_resamples=n_resamples, seed=2026)
            ci_ens_t = stratified_bootstrap_auc(ens_t, y_ref, is_ml, n_resamples=n_resamples, seed=2026)

            ref_mv = float(MEDMNIST_224_BENCHMARKS[ds]["sota_auc"])
            ref_r18 = float(DOERRICH_NATIVE224[ds]["r18"])
            ref_dn = float(DOERRICH_NATIVE224[ds]["dn121"])

            ds_out["families"][fam] = {
                "mean_val_auc": round(float(np.mean([s["best_val_auc"] for s in seeds])), 4),
                "val_selected_seed": int(val_best["seed"]),
                "mean_raw_auc": round(float(np.mean([x["raw"]["auc"] for x in per_seed_ci])), 5),
                "std_raw_auc": round(float(np.std([x["raw"]["auc"] for x in per_seed_ci], ddof=1)), 5),
                "mean_tta_auc": round(float(np.mean([x["tta"]["auc"] for x in per_seed_ci])), 5),
                "std_tta_auc": round(float(np.std([x["tta"]["auc"] for x in per_seed_ci], ddof=1)), 5),
                "val_selected_single_raw": ci_val_r,
                "val_selected_single_tta": ci_val_t,
                "ens3_raw": ci_ens_r,
                "ens3_tta": ci_ens_t,
                "per_seed": per_seed_ci,
                "beats_rule_single_raw": {
                    "vs_medvitv2l_28to224": beats_reference_rule(ci_val_r["ci95_low"], ci_val_r["ci95_high"], ref_mv),
                    "vs_doerrich_r18_native224": beats_reference_rule(ci_val_r["ci95_low"], ci_val_r["ci95_high"], ref_r18),
                    "vs_doerrich_dn121_native224": beats_reference_rule(ci_val_r["ci95_low"], ci_val_r["ci95_high"], ref_dn),
                },
                "beats_rule_single_tta": {
                    "vs_medvitv2l_28to224": beats_reference_rule(ci_val_t["ci95_low"], ci_val_t["ci95_high"], ref_mv),
                    "vs_doerrich_r18_native224": beats_reference_rule(ci_val_t["ci95_low"], ci_val_t["ci95_high"], ref_r18),
                    "vs_doerrich_dn121_native224": beats_reference_rule(ci_val_t["ci95_low"], ci_val_t["ci95_high"], ref_dn),
                },
            }

        # Paired tests on val-selected single models (Zenith v5 vs ConvNeXt-MF, v5.5 vs ConvNeXt-MF, v5.5 vs v5)
        assert y_ref is not None
        pairs = [
            ("v5_vs_convnext", "zenith_v5_297k", "convnext_mf_251k"),
            ("v55_vs_convnext", "zenith_v55_1m2_dr", "convnext_mf_251k"),
            ("v55_vs_v5", "zenith_v55_1m2_dr", "zenith_v5_297k"),
        ]
        for pname, fa, fb in pairs:
            ds_out["paired_tests_raw"][pname] = paired_bootstrap_auc_test(
                fam_valbest_raw[fa], fam_valbest_raw[fb], y_ref, is_ml, n_resamples=n_resamples, seed=2026
            )
            ds_out["paired_tests_tta"][pname] = paired_bootstrap_auc_test(
                fam_valbest_tta[fa], fam_valbest_tta[fb], y_ref, is_ml, n_resamples=n_resamples, seed=2026
            )
        save_json(out_path, {"hypothesis": "H4_bootstrap_ci", "provenance": get_provenance({"n_resamples": n_resamples}), "results": results})
        print(f"  [H4 OK] {ds} saved with 95% CIs & paired tests.", flush=True)
    return {"hypothesis": "H4_bootstrap_ci", "results": results}


# =============================================================================
# H3: Stratified 5-Fold Cross-Validation on train+val ONLY (ZERO test access!)
# =============================================================================
def _train_one_cv_fold(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    ds_name: str,
    n_classes: int,
    isotropic: bool,
    ckpt: Dict,
    arch: str,
    domain_rand: bool,
    device: torch.device,
    seed: int = 42,
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Lightweight adapter object matching _build_specialist_from_ckpt expectations
    class _DummyDS:
        pass
    dummy = _DummyDS()
    dummy.name = ds_name
    dummy.n_classes = n_classes
    dummy.is_multilabel = False

    model = _build_specialist_from_ckpt(dummy, ckpt, arch=arch, device=device)  # type: ignore[arg-type]
    is_v55 = (arch == "zenith") and (int(ckpt["base_dim"]) >= 40)
    _, ep224, bs = adaptive_finetune_schedule(len(tr_idx))
    if is_v55:
        bs = min(bs, 128)
    lr_head = 1.0e-3 if is_v55 else 1.2e-3
    lr_backbone = 4.0e-4 if is_v55 else 5.0e-4
    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": lr_backbone},
            {"params": list(model.classifier.parameters()), "lr": lr_head},
        ],
        weight_decay=2.5e-2,
        fused=(device.type == "cuda"),
    )
    ema = FusedModelEMA(model, decay=0.985)
    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    tr_t = torch.as_tensor(tr_idx, dtype=torch.long)
    va_t = torch.as_tensor(va_idx, dtype=torch.long)

    best_va_auc = -1.0
    for ep in range(1, ep224 + 1):
        warmup = max(int(ep224 * 0.12), 2)
        mult = (0.15 + 0.85 * ep / warmup) if ep <= warmup else (0.03 + 0.97 * 0.5 * (1.0 + np.cos(np.pi * (ep - warmup) / max(ep224 - warmup, 1))))
        opt.param_groups[0]["lr"] = lr_backbone * float(mult)
        opt.param_groups[1]["lr"] = lr_head * float(mult)

        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for start in range(0, len(perm), bs):
            idx = perm[start : start + bs]
            if idx.numel() < 4:
                continue
            xb = x_all.index_select(0, idx).to(device, non_blocking=True).float().mul_(1.0 / 127.5).sub_(1.0)
            if xb.size(1) == 1:
                xb = xb.expand(-1, 3, -1, -1).contiguous()
            yb = y_all.index_select(0, idx).to(device, non_blocking=True)
            xb = augment_medical_gpu(xb, isotropic=isotropic, strength=1.0, domain_rand=domain_rand)
            xb, y_soft = apply_mixup_cutmix_gpu(xb, yb, num_classes=n_classes, is_multilabel=False, mixup_alpha=0.25, cutmix_alpha=0.40, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                if arch == "zenith":
                    _, loop_logits = model.forward_with_loops(xb)
                    loss = deep_supervision_soft_loss(loop_logits, y_soft, is_multilabel=False)
                else:
                    logits = model(xb)
                    loss = -(y_soft * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            ema.update(model)

        if ep % 3 == 0 or ep == ep224:
            ema.apply(model)
            model.eval()
            pr_list, y_list = [], []
            with torch.inference_mode():
                for s in range(0, len(va_t), 192):
                    vidx = va_t[s : s + 192]
                    xv = x_all.index_select(0, vidx).to(device).float().mul_(1.0 / 127.5).sub_(1.0)
                    if xv.size(1) == 1:
                        xv = xv.expand(-1, 3, -1, -1).contiguous()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                        lg = model(xv).float()
                    pr_list.append(F.softmax(lg, dim=-1).cpu().numpy())
                    y_list.append(y_all.index_select(0, vidx).numpy())
            m = compute_medmnist_metrics(np.concatenate(pr_list, 0), np.concatenate(y_list, 0), False)
            best_va_auc = max(best_va_auc, float(m["auc"]))
            ema.restore(model)
    return round(best_va_auc, 5)


def run_h3_cv5(data_root: Path, backbones: Dict[str, Path], out_dir: Path, device: torch.device) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H3] 5-FOLD STRATIFIED CV ON TRAIN+VAL ONLY (ZERO TEST ACCESS)\n" + "=" * 84, flush=True)
    out_path = out_dir / "h3_cv5_stability.json"
    results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")).get("results", {}) if out_path.exists() else {}

    ckpts = {k: torch.load(v, map_location="cpu", weights_only=False) for k, v in backbones.items()}
    fam_cfgs = [
        ("convnext_mf_251k", "convnext", False),
        ("zenith_v5_297k", "zenith", False),
        ("zenith_v55_1m2_dr", "zenith", True),
    ]
    for ds_name in ("breastmnist", "retinamnist", "pneumoniamnist", "dermamnist"):
        ensure_medmnist_224(ds_name, data_root)
        # Strictly load ONLY train and val — NEVER touch test!
        ds = MedMNISTPlusDataset(ds_name, root=str(data_root), load_splits=("train", "val"), vram_resident=False, device=torch.device("cpu"))
        x_tv = torch.cat([ds.splits["train"][0], ds.splits["val"][0]], dim=0)
        y_tv = torch.cat([ds.splits["train"][1], ds.splits["val"][1]], dim=0)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
        folds = list(skf.split(np.zeros(len(y_tv)), y_tv.numpy()))

        ds_res = results.setdefault(ds_name, {"n_train_plus_val": int(len(y_tv)), "families": {}})
        for fam, arch, dr in fam_cfgs:
            if fam in ds_res["families"] and len(ds_res["families"][fam].get("fold_aucs", [])) == 5:
                print(f"  [SKIP] {ds_name} {fam} 5-fold CV already saved.", flush=True)
                continue
            fold_aucs = []
            for f_idx, (tr_i, va_i) in enumerate(folds, 1):
                t0 = time.perf_counter()
                auc = _train_one_cv_fold(x_tv, y_tv, tr_i, va_i, ds_name, ds.n_classes, ds.isotropic, ckpts[fam], arch, dr, device, seed=42 + f_idx)
                fold_aucs.append(auc)
                print(f"  [H3 CV5 | {ds_name:14s} | {fam:17s} | fold {f_idx}/5] val_auc={auc:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            ds_res["families"][fam] = {
                "fold_aucs": fold_aucs,
                "mean_auc": round(float(np.mean(fold_aucs)), 5),
                "std_auc": round(float(np.std(fold_aucs, ddof=1)), 5),
            }
            save_json(out_path, {"hypothesis": "H3_cv5_train_plus_val", "provenance": get_provenance(), "results": results})

        # Compute per-fold winner stability
        fams = [f[0] for f in fam_cfgs]
        fold_winners = [max(fams, key=lambda f: ds_res["families"][f]["fold_aucs"][i]) for i in range(5)]
        winner_counts = {f: fold_winners.count(f) for f in fams}
        overall_winner = max(fams, key=lambda f: ds_res["families"][f]["mean_auc"])
        ds_res["fold_winners"] = fold_winners
        ds_res["winner_counts"] = winner_counts
        ds_res["overall_cv5_winner"] = overall_winner
        ds_res["winner_stability_pct"] = round(100.0 * winner_counts[overall_winner] / 5.0, 1)
        save_json(out_path, {"hypothesis": "H3_cv5_train_plus_val", "provenance": get_provenance(), "results": results})
        del ds, x_tv, y_tv
        torch.cuda.empty_cache()
        gc.collect()
    return {"hypothesis": "H3_cv5_train_plus_val", "results": results}


# =============================================================================
# H8: Few-Shot (5 stratified subsets x 3 seeds + matched val-only LR grid)
# =============================================================================
def _train_fewshot_single(
    ds: MedMNISTPlusDataset,
    sub_idx: np.ndarray,
    ckpt: Optional[Dict],
    arch: str,
    lr_backbone: float,
    lr_head: float,
    epochs: int,
    bs: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = _build_specialist_from_ckpt(ds, ckpt=ckpt, arch=arch, device=device)
    if ckpt is not None:
        pg = [
            {"params": list(model.backbone.parameters()), "lr": lr_backbone},
            {"params": list(model.classifier.parameters()), "lr": lr_head},
        ]
    else:
        pg = [{"params": list(model.parameters()), "lr": lr_head}]
    opt = torch.optim.AdamW(pg, weight_decay=2.5e-2, fused=(device.type == "cuda"))
    ema = FusedModelEMA(model, decay=0.97)
    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    sub_t = torch.as_tensor(sub_idx, dtype=torch.long, device=ds.splits["train"][0].device)
    n_sub = int(sub_t.numel())
    eff_bs = min(bs, max(n_sub, 8))
    best_val = -1.0
    best_sd = None

    for ep in range(1, epochs + 1):
        warmup = max(int(epochs * 0.12), 2)
        mult = (0.2 + 0.8 * ep / warmup) if ep <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (ep - warmup) / max(epochs - warmup, 1))))
        for i_pg, g in enumerate(opt.param_groups):
            base = (lr_backbone if i_pg == 0 else lr_head) if ckpt is not None else lr_head
            g["lr"] = base * float(mult)
        model.train()
        perm = sub_t[torch.randperm(n_sub, device=sub_t.device)]
        for start in range(0, n_sub, eff_bs):
            idx = perm[start : start + eff_bs]
            if idx.numel() < 4:
                continue
            xb, yb = ds.fetch_batch("train", idx, resolution=224, device=device)
            xb = augment_medical_gpu(xb, isotropic=ds.isotropic, strength=1.0, domain_rand=False)
            xb, y_soft = apply_mixup_cutmix_gpu(xb, yb, num_classes=ds.n_classes, is_multilabel=ds.is_multilabel, mixup_alpha=0.2, cutmix_alpha=0.35, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                if arch == "zenith":
                    _, loop_logits = model.forward_with_loops(xb)
                    loss = deep_supervision_soft_loss(loop_logits, y_soft, is_multilabel=ds.is_multilabel)
                else:
                    logits = model(xb)
                    loss = -(y_soft * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            ema.update(model)
        if ep % 2 == 0 or ep == epochs:
            ema.apply(model)
            vm, _, _ = _eval_model_probs(model, ds, "val", device=device, resolution=224, batch_size=192)
            if float(vm["auc"]) > best_val:
                best_val = float(vm["auc"])
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.restore(model)

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    tm_raw, _, _ = _eval_model_probs(model, ds, "test", device=device, resolution=224, batch_size=192, d4_tta=False)
    tm_tta, _, _ = _eval_model_probs(model, ds, "test", device=device, resolution=224, batch_size=192, d4_tta=True)
    return {
        "best_val_auc": round(best_val, 5),
        "test_raw_auc": round(float(tm_raw["auc"]), 5),
        "test_tta_auc": round(float(tm_tta["auc"]), 5),
        "test_raw_acc": round(float(tm_raw["acc"]), 2),
    }


def run_h8_fewshot(data_root: Path, backbones: Dict[str, Path], out_dir: Path, device: torch.device) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H8] FEW-SHOT AUDIT (5 SUBSETS x 3 SEEDS + MATCHED VAL-ONLY HP SEARCH)\n" + "=" * 84, flush=True)
    out_path = out_dir / "h8_fewshot_multisubset.json"
    results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")).get("results", {}) if out_path.exists() else {}

    v5_ck = torch.load(backbones["zenith_v5_297k"], map_location="cpu", weights_only=False)
    cn_ck = torch.load(backbones["convnext_mf_251k"], map_location="cpu", weights_only=False)

    plan = [
        ("dermamnist", [(0.01, 40, 64), (0.05, 30, 96), (0.10, 24, 128)]),
        ("octmnist", [(0.01, 30, 96)]),
    ]
    subset_seeds = [0, 1, 2, 3, 4]
    train_seeds = [42, 43, 44]

    for ds_name, fracs in plan:
        ensure_medmnist_224(ds_name, data_root)
        ds = MedMNISTPlusDataset(ds_name, root=str(data_root), load_splits=("train", "val", "test"), vram_resident=False, device=device)
        y_tr = ds.splits["train"][1].cpu().numpy()
        ds_res = results.setdefault(ds_name, {})

        for frac, ep, bs in fracs:
            fkey = f"{int(round(frac * 100))}pct"
            if fkey in ds_res and ds_res[fkey].get("complete"):
                print(f"  [SKIP] {ds_name} {fkey} already complete.", flush=True)
                continue

            # Matched HP search strictly on subset_seed=0, train_seed=42, VAL ONLY!
            sub0 = _stratified_subset_indices(y_tr, frac, seed=0)
            best_hp: Dict[str, Tuple[float, float]] = {}
            hp_grids = {
                "zenith_v5_scratch": ("zenith", None, [(1.0e-3, 1.0e-3), (2.2e-3, 2.2e-3), (3.5e-3, 3.5e-3)]),
                "convnext_251k_scratch": ("convnext", None, [(1.0e-3, 1.0e-3), (2.2e-3, 2.2e-3), (3.5e-3, 3.5e-3)]),
                "zenith_medfound_v5": ("zenith", v5_ck, [(3.0e-4, 8.0e-4), (5.0e-4, 1.2e-3)]),
                "convnext_medfound_251k": ("convnext", cn_ck, [(3.0e-4, 8.0e-4), (5.0e-4, 1.2e-3)]),
            }
            print(f"\n  [H8 | {ds_name} {fkey} | N={len(sub0)}] Matched val-only LR grid search...", flush=True)
            for label, (arch, ck, grid) in hp_grids.items():
                best_v, best_pair = -1.0, grid[0]
                for lr_b, lr_h in grid:
                    r = _train_fewshot_single(ds, sub0, ck, arch, lr_b, lr_h, ep, bs, seed=42, device=device)
                    if r["best_val_auc"] > best_v:
                        best_v = r["best_val_auc"]
                        best_pair = (lr_b, lr_h)
                best_hp[label] = best_pair
                print(f"    {label:24s} -> val-selected LR={best_pair} (val_auc={best_v:.4f})", flush=True)

            # Evaluate 5 subsets x 3 seeds = 15 runs per model using val-selected HPs
            models_out: Dict[str, Any] = {}
            for label, (arch, ck, _) in hp_grids.items():
                lr_b, lr_h = best_hp[label]
                runs = []
                for s_seed in subset_seeds:
                    sub_i = _stratified_subset_indices(y_tr, frac, seed=s_seed)
                    for t_seed in train_seeds:
                        r = _train_fewshot_single(ds, sub_i, ck, arch, lr_b, lr_h, ep, bs, seed=t_seed, device=device)
                        runs.append({"subset_seed": s_seed, "train_seed": t_seed, **r})
                raws = [x["test_raw_auc"] for x in runs]
                ttas = [x["test_tta_auc"] for x in runs]
                models_out[label] = {
                    "val_selected_lr": list(best_hp[label]),
                    "n_runs": len(runs),
                    "test_raw_mean": round(float(np.mean(raws)), 5),
                    "test_raw_std": round(float(np.std(raws, ddof=1)), 5),
                    "test_tta_mean": round(float(np.mean(ttas)), 5),
                    "test_tta_std": round(float(np.std(ttas, ddof=1)), 5),
                    "runs": runs,
                }
                print(
                    f"    [15 runs] {label:24s} | RAW={models_out[label]['test_raw_mean']:.4f}±{models_out[label]['test_raw_std']:.4f} "
                    f"| TTA={models_out[label]['test_tta_mean']:.4f}±{models_out[label]['test_tta_std']:.4f}",
                    flush=True,
                )

            ds_res[fkey] = {
                "complete": True,
                "n_labels": int(len(sub0)),
                "models": models_out,
                "scratch_diff_raw_zenith_minus_cn": round(
                    models_out["zenith_v5_scratch"]["test_raw_mean"] - models_out["convnext_251k_scratch"]["test_raw_mean"], 5
                ),
                "medfound_diff_raw_zenith_minus_cn": round(
                    models_out["zenith_medfound_v5"]["test_raw_mean"] - models_out["convnext_medfound_251k"]["test_raw_mean"], 5
                ),
            }
            save_json(out_path, {"hypothesis": "H8_fewshot_5x3_matched_hp", "provenance": get_provenance(), "results": results})
        del ds
        torch.cuda.empty_cache()
        gc.collect()
    return {"hypothesis": "H8_fewshot_5x3_matched_hp", "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase A GPU Training Rigor Audits (H2, H4, H3-CV5, H8).")
    parser.add_argument("--data_root", type=str, default="/content/zenith_work/medmnist_224")
    parser.add_argument("--backbone_dir", type=str, default="/content/zenith_work/backbones")
    parser.add_argument("--work_dir", type=str, default="/content/zenith_work/rigor_audit_work")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "benchmarks/medmnist_2d/rigor_audit"))
    parser.add_argument("--only", type=str, default="h2_variance,h4_probs_ci,h3_cv5,h8_fewshot")
    parser.add_argument(
        "--h4_datasets",
        type=str,
        default="breastmnist,retinamnist,pneumoniamnist,bloodmnist,dermamnist,organamnist,organcmnist,organsmnist",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    backbone_dir = Path(args.backbone_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = download_backbones(backbone_dir)

    tasks = [t.strip() for t in args.only.split(",") if t.strip()]
    for t in tasks:
        if t == "h2_variance":
            run_h2_variance(data_root, backbones, out_dir, work_dir)
        elif t == "h4_probs_ci":
            h4_ds = [d.strip() for d in args.h4_datasets.split(",") if d.strip()]
            run_h4_probs_ci(data_root, backbones, out_dir, work_dir, datasets=h4_ds)
        elif t == "h3_cv5":
            run_h3_cv5(data_root, backbones, out_dir, device)
        elif t == "h8_fewshot":
            run_h8_fewshot(data_root, backbones, out_dir, device)
        else:
            raise ValueError(f"Unknown task: {t}")


if __name__ == "__main__":
    main()
