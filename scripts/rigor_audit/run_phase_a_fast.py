#!/usr/bin/env python3
"""
Phase A Fast Scientific Rigor Audit Runner (H10 Lean 4, H11 Leakage, H9 Full-Test INT8,
H7 Non-Circular OOD + MedMNIST-C, H6 Pre-Registered External BUS-BRA Validation).

Rules enforced:
- NEVER modifies or overwrites anything in `benchmarks/medmnist_2d/frontier_results/`.
- Saves all new results under `benchmarks/medmnist_2d/rigor_audit/` with full provenance
  (command, git commit, GPU/CPU, PyTorch/CUDA/ONNX versions, timestamp).
- NEVER uploads anything to Hugging Face or pushes to GitHub.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.medmnist_2d.frontier_multigrid.multigrid_data import (  # noqa: E402
    ALL_MEDMNIST2D_DATASETS,
    MedMNISTPlusDataset,
    compute_medmnist_metrics,
)
from benchmarks.medmnist_2d.frontier_multigrid.superpaper_suite import (  # noqa: E402
    _apply_ood_corruption,
    _build_specialist_from_ckpt,
    _compute_calibration_metrics,
)
from scripts.rigor_audit.bootstrap_ci import (  # noqa: E402
    compute_acc,
    compute_auc,
    paired_bootstrap_auc_test,
    stratified_bootstrap_auc,
)


def get_provenance(extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"
    info: Dict[str, Any] = {
        "command": " ".join(sys.argv),
        "git_commit": commit,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if extra:
        info.update(extra)
    return info


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def ensure_medmnist_224(ds_name: str, data_root: Path, max_retries: int = 4) -> Path:
    import medmnist
    from medmnist import INFO

    data_root.mkdir(parents=True, exist_ok=True)
    npz_path = data_root / f"{ds_name}_224.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path) as d:
                _ = d["test_images"].shape
            return npz_path
        except Exception:
            npz_path.unlink(missing_ok=True)
    cls = getattr(medmnist, INFO[ds_name]["python_class"])
    for attempt in range(1, max_retries + 1):
        try:
            cls(split="train", root=str(data_root), size=224, download=True)
            return npz_path
        except Exception as exc:
            if attempt == max_retries:
                raise
            print(f"  [WARN] download retry {attempt}/{max_retries} for {ds_name}: {exc}", flush=True)
            npz_path.unlink(missing_ok=True)
            time.sleep(8 * attempt)
    return npz_path


# =============================================================================
# H10: Lean 4 clean build + verbatim `#print axioms`
# =============================================================================
def run_h10_lean(out_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H10] LEAN 4 CLEAN BUILD & AXIOM VERIFICATION\n" + "=" * 84, flush=True)
    lean_dir = REPO_ROOT / "formal_lean"
    elan_bin = Path.home() / ".elan" / "bin"
    env = os.environ.copy()
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"

    lake_exe = shutil.which("lake", path=env["PATH"])
    if not lake_exe:
        print("  Installing elan / Lean 4 toolchain from lean-toolchain...", flush=True)
        subprocess.run(
            ["bash", "-lc", "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none"],
            check=True,
            env=env,
        )
        lake_exe = shutil.which("lake", path=env["PATH"])
    assert lake_exe, "lake executable not found after elan install"

    toolchain = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    lean_ver = subprocess.run([lake_exe, "env", "lean", "--version"], cwd=str(lean_dir), capture_output=True, text=True, env=env)
    subprocess.run([lake_exe, "clean"], cwd=str(lean_dir), check=True, env=env)
    t0 = time.perf_counter()
    build_res = subprocess.run([lake_exe, "build"], cwd=str(lean_dir), capture_output=True, text=True, env=env)
    elapsed = round(time.perf_counter() - t0, 1)

    combined = (build_res.stdout or "") + "\n" + (build_res.stderr or "")
    axiom_lines = [ln.strip() for ln in combined.splitlines() if "depends on axioms:" in ln or "does not depend on any axioms" in ln]
    sorry_lines = [ln.strip() for ln in combined.splitlines() if "sorryAx" in ln or "declaration uses 'sorry'" in ln]
    custom_axioms = []
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for ln in axiom_lines:
        if "[" in ln and "]" in ln:
            inner = ln[ln.index("[") + 1 : ln.index("]")]
            axs = {a.strip() for a in inner.split(",") if a.strip()}
            extra = axs - allowed
            if extra:
                custom_axioms.append({"line": ln, "extra": sorted(extra)})

    report = {
        "hypothesis": "H10_lean4",
        "provenance": get_provenance({"lean_toolchain": toolchain, "lean_version": lean_ver.stdout.strip()}),
        "lake_build_returncode": build_res.returncode,
        "elapsed_seconds": elapsed,
        "n_axiom_reports": len(axiom_lines),
        "n_sorry_mentions": len(sorry_lines),
        "custom_axioms": custom_axioms,
        "axiom_lines": axiom_lines,
        "build_log_tail": combined.splitlines()[-40:],
    }
    save_json(out_dir / "h10_lean4_build.json", report)
    print(f"  [H10 DONE] rc={build_res.returncode} | axioms_printed={len(axiom_lines)} | sorry={len(sorry_lines)} | custom_axioms={len(custom_axioms)} | {elapsed}s", flush=True)
    return report


# =============================================================================
# H11: Exact SHA-256 + Perceptual dHash Deduplication across all 12 MedMNIST+
# =============================================================================
def _dhash64_batch(imgs_uint8: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    """Fast vectorized 64-bit difference hash (8x9 grayscale area resize) for uint8 [N,H,W] or [N,H,W,C]."""
    n = len(imgs_uint8)
    out = np.empty(n, dtype=np.uint64)
    weights = (np.uint64(1) << np.arange(64, dtype=np.uint64)).reshape(1, 64)
    for start in range(0, n, chunk_size):
        chunk = imgs_uint8[start : start + chunk_size]
        t = torch.from_numpy(np.ascontiguousarray(chunk)).float()
        if t.ndim == 4:
            # Standard Rec.601 luminance grayscale [B, 1, H, W]
            t = (0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]).unsqueeze(1)
        else:
            t = t.unsqueeze(1)
        small = F.interpolate(t, size=(8, 9), mode="bilinear", align_corners=False).squeeze(1).numpy()
        bits = (small[:, :, 1:] > small[:, :, :-1]).reshape(len(chunk), 64).astype(np.uint64)
        out[start : start + len(chunk)] = np.sum(bits * weights, axis=1, dtype=np.uint64)
    return out


def run_h11_leakage(data_root: Path, out_dir: Path, cleanup_npz: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 84 + "\n[H11] IMAGE HASH LEAKAGE AUDIT (12/12 MEDMNIST+ 224x224)\n" + "=" * 84, flush=True)
    per_ds: Dict[str, Any] = {}
    global_train_sha: Dict[str, List[str]] = {}
    global_test_sha: Dict[str, List[str]] = {}

    for ds_name in ALL_MEDMNIST2D_DATASETS:
        npz_path = ensure_medmnist_224(ds_name, data_root)
        with np.load(npz_path) as data:
            sha_sets: Dict[str, set] = {}
            dhash_sets: Dict[str, set] = {}
            counts: Dict[str, int] = {}
            for sp in ("train", "val", "test"):
                imgs = data[f"{sp}_images"]
                counts[sp] = int(len(imgs))
                shas = [hashlib.sha256(np.ascontiguousarray(imgs[i]).tobytes()).hexdigest() for i in range(len(imgs))]
                s_set = set(shas)
                sha_sets[sp] = s_set
                dhashes = _dhash64_batch(imgs)
                dhash_sets[sp] = set(int(v) for v in dhashes)
                if sp == "train":
                    for h in s_set:
                        global_train_sha.setdefault(h, []).append(ds_name)
                elif sp == "test":
                    for h in s_set:
                        global_test_sha.setdefault(h, []).append(ds_name)

        tr_te_exact = len(sha_sets["train"] & sha_sets["test"])
        tr_va_exact = len(sha_sets["train"] & sha_sets["val"])
        va_te_exact = len(sha_sets["val"] & sha_sets["test"])
        tr_te_dhash = len(dhash_sets["train"] & dhash_sets["test"])
        tr_internal_dups = counts["train"] - len(sha_sets["train"])
        te_internal_dups = counts["test"] - len(sha_sets["test"])
        per_ds[ds_name] = {
            "n_train": counts["train"],
            "n_val": counts["val"],
            "n_test": counts["test"],
            "train_internal_exact_dups": tr_internal_dups,
            "test_internal_exact_dups": te_internal_dups,
            "train_test_exact_sha256_overlap": tr_te_exact,
            "train_val_exact_sha256_overlap": tr_va_exact,
            "val_test_exact_sha256_overlap": va_te_exact,
            "train_test_dhash64_exact_match": tr_te_dhash,
        }
        print(
            f"  {ds_name:14s} | N=({counts['train']:6d}/{counts['val']:5d}/{counts['test']:5d}) | "
            f"exact tr∩te={tr_te_exact:4d} | tr∩va={tr_va_exact:4d} | va∩te={va_te_exact:4d} | "
            f"dHash0 tr∩te={tr_te_dhash:4d} | int_dups(tr/te)={tr_internal_dups}/{te_internal_dups}",
            flush=True,
        )
        if cleanup_npz and ds_name in ("pathmnist", "tissuemnist", "octmnist", "chestmnist"):
            npz_path.unlink(missing_ok=True)
        gc.collect()

    # Cross-dataset exact SHA-256 overlap: train of dataset A vs test of dataset B (A != B)
    cross_overlaps: Dict[str, int] = {}
    for h, te_list in global_test_sha.items():
        if h in global_train_sha:
            for a in global_train_sha[h]:
                for b in te_list:
                    if a != b:
                        key = f"{a}_train -> {b}_test"
                        cross_overlaps[key] = cross_overlaps.get(key, 0) + 1

    report = {
        "hypothesis": "H11_leakage",
        "provenance": get_provenance(),
        "per_dataset": per_ds,
        "cross_dataset_train_to_test_exact_sha256": cross_overlaps,
        "organ_acs_patient_split_note": (
            "Verified from Yang et al. (arXiv:2110.14795 p. 5): OrganA, OrganC, and OrganS share "
            "the exact same patient-level LiTS CT scan split (115 train / 16 val / 70 test volumes)."
        ),
    }
    save_json(out_dir / "h11_leakage_hashes.json", report)
    print(f"  [H11 DONE] Cross-dataset train->test exact SHA-256 pairs: {cross_overlaps}", flush=True)
    return report


# =============================================================================
# H9: Full Official Test Evaluation of FP32 vs Dynamic INT8 ONNX across all 12 datasets
# =============================================================================
def _eval_onnx_full_test(onnx_path: Path, ds: MedMNISTPlusDataset, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Use CPUExecutionProvider to match real zero-GPU edge deployment exactly!
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    n_test = ds.n_test
    probs_all = []
    targs_all = []
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        idx = torch.arange(start, end)
        xb, yb = ds.fetch_batch("test", idx, resolution=224, device=torch.device("cpu"))
        logits = sess.run(None, {in_name: xb.numpy().astype(np.float32)})[0]
        lg_t = torch.from_numpy(logits).float()
        pr = torch.sigmoid(lg_t) if ds.is_multilabel else F.softmax(lg_t, dim=-1)
        probs_all.append(pr.numpy())
        targs_all.append(yb.numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(targs_all, axis=0)


def run_h9_int8(data_root: Path, onnx_cache: Path, out_dir: Path, families: List[str] | None = None) -> Dict[str, Any]:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    print("\n" + "=" * 84 + "\n[H9] FULL-TEST FP32 vs INT8 ONNX AUDIT (12/12 MEDMNIST+)\n" + "=" * 84, flush=True)
    fam_specs = [
        ("zenith_v5_297k", "zenith_v5"),
        ("convnext_mf_251k", "convnext_mf"),
        ("zenith_v55_1m2_dr", "zenith_v55"),
    ]
    if families:
        fam_specs = [f for f in fam_specs if f[0] in families]
    else:
        # Audit Zenith v5 (exact model behind the paper's 93.75% claim) and ConvNeXt-MF first across all 12 datasets
        fam_specs = [f for f in fam_specs if f[0] in ("zenith_v5_297k", "convnext_mf_251k")]

    ordered_datasets = (
        "breastmnist", "retinamnist", "pneumoniamnist", "octmnist", "dermamnist", "bloodmnist",
        "pathmnist", "organcmnist", "organsmnist", "organamnist", "chestmnist", "tissuemnist",
    )
    out_file = out_dir / "h9_full_test_int8.json"
    results: Dict[str, Dict[str, Any]] = json.loads(out_file.read_text(encoding="utf-8")).get("results", {}) if out_file.exists() else {}
    for f in fam_specs:
        results.setdefault(f[0], {})

    for ds_name in ordered_datasets:
        if all(ds_name in results.get(f[0], {}) for f in fam_specs):
            print(f"  [SKIP H9] {ds_name} already evaluated for requested families.", flush=True)
            continue
        ensure_medmnist_224(ds_name, data_root)
        ds = MedMNISTPlusDataset(ds_name, root=str(data_root), load_splits=("test",), vram_resident=False, device=torch.device("cpu"))
        for fam_dir, prefix in fam_specs:
            if ds_name in results[fam_dir]:
                continue
            fp32_rel = f"onnx/{fam_dir}/{prefix}_{ds_name}_224_fp32.onnx"
            int8_rel = f"onnx/{fam_dir}/{prefix}_{ds_name}_224_int8_dyn.onnx"
            fp32_p = Path(hf_hub_download(repo_id="luisagreda-aidev/zenith-medfound", filename=fp32_rel, local_dir=str(onnx_cache)))
            int8_p = Path(hf_hub_download(repo_id="luisagreda-aidev/zenith-medfound", filename=int8_rel, local_dir=str(onnx_cache)))

            p_fp32, y_te = _eval_onnx_full_test(fp32_p, ds, batch_size=128)
            p_int8, _ = _eval_onnx_full_test(int8_p, ds, batch_size=128)

            auc_fp32 = compute_auc(p_fp32, y_te, ds.is_multilabel)
            auc_int8 = compute_auc(p_int8, y_te, ds.is_multilabel)
            acc_fp32 = compute_acc(p_fp32, y_te, ds.is_multilabel)
            acc_int8 = compute_acc(p_int8, y_te, ds.is_multilabel)
            if ds.is_multilabel:
                top1_agree = float(((p_fp32 >= 0.5) == (p_int8 >= 0.5)).mean() * 100.0)
            else:
                top1_agree = float((p_fp32.argmax(axis=1) == p_int8.argmax(axis=1)).mean() * 100.0)
            b_fp32 = stratified_bootstrap_auc(p_fp32, y_te, ds.is_multilabel, n_resamples=2000, seed=2026)
            b_int8 = stratified_bootstrap_auc(p_int8, y_te, ds.is_multilabel, n_resamples=2000, seed=2026)

            entry = {
                "n_test": int(ds.n_test),
                "fp32_auc": round(auc_fp32, 5),
                "fp32_ci95": [b_fp32["ci95_low"], b_fp32["ci95_high"]],
                "fp32_acc": round(acc_fp32, 2),
                "int8_auc": round(auc_int8, 5),
                "int8_ci95": [b_int8["ci95_low"], b_int8["ci95_high"]],
                "int8_acc": round(acc_int8, 2),
                "delta_auc_int8_minus_fp32": round(auc_int8 - auc_fp32, 5),
                "delta_acc_int8_minus_fp32": round(acc_int8 - acc_fp32, 2),
                "top1_agreement_pct": round(top1_agree, 2),
                "fp32_kb": round(fp32_p.stat().st_size / 1024.0, 1),
                "int8_kb": round(int8_p.stat().st_size / 1024.0, 1),
            }
            results[fam_dir][ds_name] = entry
            print(
                f"  [{fam_dir:17s} | {ds_name:14s} | n={ds.n_test:5d}] "
                f"FP32={auc_fp32:.4f} -> INT8={auc_int8:.4f} (ΔAUC={auc_int8-auc_fp32:+.4f}, "
                f"ΔACC={acc_int8-acc_fp32:+.2f}%, agree={top1_agree:5.2f}%)",
                flush=True,
            )
        del ds
        gc.collect()
        save_json(out_dir / "h9_full_test_int8.json", {
            "hypothesis": "H9_int8_full_test",
            "provenance": get_provenance({"onnxruntime_version": ort.__version__, "provider": "CPUExecutionProvider"}),
            "results": results,
        })

    # Compute summary per family
    summary = {}
    for fam_dir, dmap in results.items():
        deltas = [v["delta_auc_int8_minus_fp32"] for v in dmap.values()]
        agrees = [v["top1_agreement_pct"] for v in dmap.values()]
        summary[fam_dir] = {
            "n_datasets": len(dmap),
            "mean_fp32_auc": round(float(np.mean([v["fp32_auc"] for v in dmap.values()])), 5),
            "mean_int8_auc": round(float(np.mean([v["int8_auc"] for v in dmap.values()])), 5),
            "mean_delta_auc": round(float(np.mean(deltas)), 5),
            "worst_delta_auc": round(float(np.min(deltas)), 5),
            "mean_top1_agreement_pct": round(float(np.mean(agrees)), 2),
        }
    final = {
        "hypothesis": "H9_int8_full_test",
        "provenance": get_provenance({"onnxruntime_version": ort.__version__, "provider": "CPUExecutionProvider"}),
        "summary": summary,
        "results": results,
    }
    save_json(out_dir / "h9_full_test_int8.json", final)
    print(f"\n  [H9 SUMMARY] {json.dumps(summary, indent=2)}", flush=True)
    return final


# =============================================================================
# H7: Non-Circular OOD Robustness (Seen vs Genuinely Unseen + MedMNIST-C)
# =============================================================================
def _apply_unseen_corruption(x: torch.Tensor, mode: str, seed: int = 42) -> torch.Tensor:
    """Genuinely unseen corruptions NOT parameterized in DomainRand (input float in [-1, 1])."""
    if mode in ("clean", "gamma_shift", "stain_shift", "optical_blur", "sensor_noise"):
        return _apply_ood_corruption(x, mode, seed=seed)
    if mode == "motion_blur":
        # 1x9 horizontal motion blur kernel (never in DomainRand)
        k = torch.ones((x.size(1), 1, 1, 9), device=x.device, dtype=x.dtype) / 9.0
        return F.conv2d(F.pad(x, (4, 4, 0, 0), mode="reflect"), k, groups=x.size(1))
    if mode == "pixelation_4x":
        # 4x down-up nearest-neighbor pixelation artifact (digital compression)
        H, W = x.shape[-2], x.shape[-1]
        small = F.interpolate(x, size=(H // 4, W // 4), mode="area")
        return F.interpolate(small, size=(H, W), mode="nearest")
    if mode == "jpeg_q20":
        # Genuine PIL JPEG quality=20 block quantization artifacts
        arr_u8 = ((x.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        out_list = []
        for img in arr_u8:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=20)
            buf.seek(0)
            dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            out_list.append(dec)
        out_t = torch.from_numpy(np.stack(out_list, axis=0)).permute(0, 3, 1, 2).to(device=x.device, dtype=x.dtype)
        return out_t
    if mode == "contrast_down":
        # Severe contrast compression toward global mean (factor = 0.40)
        m = x.mean(dim=(-2, -1), keepdim=True)
        return (m + 0.40 * (x - m)).clamp(-1.5, 1.5)
    if mode == "salt_pepper":
        # Impulsive dead/saturated pixel noise (p = 0.04, non-Gaussian)
        g = torch.Generator(device=x.device)
        g.manual_seed(seed)
        u = torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], generator=g, device=x.device)
        out = x.clone()
        out = torch.where(u < 0.02, torch.full_like(out, -1.0), out)
        out = torch.where(u > 0.98, torch.full_like(out, 1.0), out)
        return out
    if mode == "vignette_dark":
        # Radial illumination falloff (fundus/endoscope/microscope edge vignetting)
        H, W = x.shape[-2], x.shape[-1]
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W)
        r2 = (xx * xx + yy * yy).clamp(0.0, 2.0)
        mask = (1.0 - 0.55 * (r2 / 2.0)).clamp(0.25, 1.0)
        x01 = ((x + 1.0) * 0.5).clamp(0.0, 1.0) * mask
        return x01 * 2.0 - 1.0
    raise ValueError(f"Unknown corruption mode: {mode}")


@torch.no_grad()
def run_h7_ood(data_root: Path, backbone_dir: Path, out_dir: Path, device: torch.device) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    print("\n" + "=" * 84 + "\n[H7] NON-CIRCULAR OOD AUDIT (SEEN vs GENUINELY UNSEEN CORRUPTIONS)\n" + "=" * 84, flush=True)
    ckpt_files = {
        "zenith_v5_noDR": ("zenith", "pytorch/zenith_medfound_v5_297k.pt"),
        "convnext_mf_noDR": ("convnext", "pytorch/convnext_medfound_251k.pt"),
        "zenith_v55_DR": ("zenith", "pytorch/zenith_medfound_v55_1m2_dr.pt"),
    }
    ckpts = {}
    for name, (arch, hf_rel) in ckpt_files.items():
        p = hf_hub_download(repo_id="luisagreda-aidev/zenith-medfound", filename=hf_rel, local_dir=str(backbone_dir))
        ckpts[name] = (arch, torch.load(p, map_location="cpu", weights_only=False))

    seen_modes = ["gamma_shift", "stain_shift", "sensor_noise"]
    unseen_modes = ["optical_blur", "motion_blur", "jpeg_q20", "pixelation_4x", "contrast_down", "salt_pepper", "vignette_dark"]
    all_modes = ["clean"] + seen_modes + unseen_modes
    ood_datasets = ["bloodmnist", "dermamnist", "pathmnist", "octmnist", "organcmnist", "pneumoniamnist"]

    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    results: Dict[str, Dict[str, Any]] = {m: {} for m in ckpts}

    for ds_name in ood_datasets:
        ensure_medmnist_224(ds_name, data_root)
        ds = MedMNISTPlusDataset(ds_name, root=str(data_root), load_splits=("test",), vram_resident=False, device=device)
        for mname, (arch, ck) in ckpts.items():
            model = _build_specialist_from_ckpt(ds, ck, arch=arch, device=device)
            model.eval()
            ds_res: Dict[str, Any] = {}
            for mode in all_modes:
                probs_list, targs_list = [], []
                for start in range(0, ds.n_test, 128):
                    idx = torch.arange(start, min(start + 128, ds.n_test))
                    xb, yb = ds.fetch_batch("test", idx, resolution=224, device=device)
                    if mode != "clean":
                        xb = _apply_unseen_corruption(xb, mode, seed=42 + start)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                        lg = model(xb).float()
                    pr = torch.sigmoid(lg) if ds.is_multilabel else F.softmax(lg, dim=-1)
                    probs_list.append(pr.cpu().numpy())
                    targs_list.append(yb.cpu().numpy())
                probs = np.concatenate(probs_list, axis=0)
                targs = np.concatenate(targs_list, axis=0)
                met = compute_medmnist_metrics(probs, targs, ds.is_multilabel)
                cal = _compute_calibration_metrics(probs, targs, ds.is_multilabel)
                ds_res[mode] = {"auc": round(float(met["auc"]), 4), "acc": round(float(met["acc"]), 2), **cal}
            clean_auc = ds_res["clean"]["auc"]
            seen_mean = float(np.mean([ds_res[k]["auc"] for k in seen_modes]))
            unseen_mean = float(np.mean([ds_res[k]["auc"] for k in unseen_modes]))
            ds_res["seen_mean_auc"] = round(seen_mean, 4)
            ds_res["seen_drop"] = round(clean_auc - seen_mean, 4)
            ds_res["unseen_mean_auc"] = round(unseen_mean, 4)
            ds_res["unseen_drop"] = round(clean_auc - unseen_mean, 4)
            results[mname][ds_name] = ds_res
            print(
                f"  [{mname:17s} | {ds_name:14s}] clean={clean_auc:.4f} | "
                f"SEEN drop={ds_res['seen_drop']:+.4f} | UNSEEN(7) drop={ds_res['unseen_drop']:+.4f}",
                flush=True,
            )
            del model
        del ds
        torch.cuda.empty_cache()
        gc.collect()

    summary = {}
    for mname, dmap in results.items():
        summary[mname] = {
            "mean_clean_auc": round(float(np.mean([v["clean"]["auc"] for v in dmap.values()])), 4),
            "mean_clean_ece": round(float(np.mean([v["clean"]["ece"] for v in dmap.values()])), 4),
            "mean_seen_drop": round(float(np.mean([v["seen_drop"] for v in dmap.values()])), 4),
            "mean_unseen_drop": round(float(np.mean([v["unseen_drop"] for v in dmap.values()])), 4),
            "per_corruption_mean_drop": {
                mode: round(float(np.mean([v["clean"]["auc"] - v[mode]["auc"] for v in dmap.values()])), 4)
                for mode in (seen_modes + unseen_modes)
            },
        }
    report = {
        "hypothesis": "H7_noncircular_ood",
        "provenance": get_provenance(),
        "seen_modes": seen_modes,
        "unseen_modes": unseen_modes,
        "summary": summary,
        "results": results,
    }
    save_json(out_dir / "h7_noncircular_ood.json", report)
    print(f"\n  [H7 SUMMARY]\n{json.dumps(summary, indent=2)}", flush=True)
    return report


# =============================================================================
# H6: Pre-Registered External Validation — BUS-BRA (Zenodo 10.5281/zenodo.8231412, CC-BY-4.0)
# =============================================================================
@torch.no_grad()
def run_h6_busbra(data_root: Path, backbone_dir: Path, out_dir: Path, device: torch.device) -> Dict[str, Any]:
    import csv
    from huggingface_hub import hf_hub_download

    print("\n" + "=" * 84 + "\n[H6] PRE-REGISTERED EXTERNAL VALIDATION: BUS-BRA (CC-BY-4.0, Zenodo 8231412)\n" + "=" * 84, flush=True)
    ext_dir = data_root / "external_busbra"
    ext_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ext_dir / "BUSBRA.zip"
    if not zip_path.exists():
        url = "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"
        print(f"  Downloading BUS-BRA from {url} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ZenithRigorAudit/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            zip_path.write_bytes(resp.read())
        print(f"  [OK] BUSBRA.zip ({zip_path.stat().st_size/(1024*1024):.1f} MB)", flush=True)

    extract_dir = ext_dir / "extracted"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    csv_candidates = list(extract_dir.rglob("bus_data.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"bus_data.csv not found inside {extract_dir}")
    csv_path = csv_candidates[0]
    img_root = csv_path.parent / "Images"
    if not img_root.exists():
        img_root = next(extract_dir.rglob("Images"))

    images_u8 = []
    labels = []
    patient_ids = []
    busbra_shas = set()
    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row.get("ID") or row.get("id") or next(iter(row.values()))
            pathology = (row.get("Pathology") or row.get("pathology") or "").strip().lower()
            if pathology not in ("benign", "malignant"):
                continue
            p_file = img_root / f"{img_id}.png"
            if not p_file.exists():
                matches = list(img_root.glob(f"{img_id}.*"))
                if not matches:
                    continue
                p_file = matches[0]
            im = Image.open(p_file).convert("L").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
            images_u8.append(arr)
            # Exact MedMNIST BreastMNIST mapping: 0 = malignant, 1 = normal/benign
            labels.append(1 if pathology == "benign" else 0)
            # Patient ID prefix (e.g., bus_0001-l -> bus_0001)
            pid = img_id.rsplit("-", 1)[0] if "-" in img_id else img_id
            patient_ids.append(pid)
            busbra_shas.add(hashlib.sha256(arr.tobytes()).hexdigest())

    x_all = torch.from_numpy(np.stack(images_u8, axis=0)).unsqueeze(1)  # [N, 1, 224, 224] uint8
    y_all = np.asarray(labels, dtype=np.int64)
    pid_all = np.asarray(patient_ids)
    print(f"  Loaded BUS-BRA: N={len(y_all)} images ({len(np.unique(pid_all))} patients) | benign(1)={int((y_all==1).sum())}, malignant(0)={int((y_all==0).sum())}", flush=True)

    # Check exact SHA-256 overlap with BreastMNIST 224
    breast_npz = ensure_medmnist_224("breastmnist", data_root)
    breast_shas = set()
    with np.load(breast_npz) as bd:
        for sp in ("train", "val", "test"):
            for img in bd[f"{sp}_images"]:
                breast_shas.add(hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest())
    hash_overlap = len(busbra_shas & breast_shas)
    print(f"  Exact SHA-256 overlap BUS-BRA vs BreastMNIST(all splits): {hash_overlap}", flush=True)

    # Evaluate frozen Phase 1 models (zero-shot breastmnist head)
    ckpt_files = {
        "phase1_zenith_v5_297k": ("zenith", "pytorch/zenith_medfound_v5_297k.pt"),
        "phase1_convnext_mf_251k": ("convnext", "pytorch/convnext_medfound_251k.pt"),
        "phase1_zenith_v55_1m2_dr": ("zenith", "pytorch/zenith_medfound_v55_1m2_dr.pt"),
    }
    ds_dummy = MedMNISTPlusDataset("breastmnist", root=str(data_root), load_splits=("test",), vram_resident=False, device=device)

    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16

    model_probs: Dict[str, np.ndarray] = {}
    model_metrics: Dict[str, Any] = {}

    for mname, (arch, hf_rel) in ckpt_files.items():
        p = hf_hub_download(repo_id="luisagreda-aidev/zenith-medfound", filename=hf_rel, local_dir=str(backbone_dir))
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = _build_specialist_from_ckpt(ds_dummy, ck, arch=arch, device=device)
        model.eval()
        probs_chunks = []
        for start in range(0, len(x_all), 128):
            xb = x_all[start : start + 128].to(device).float().mul_(1.0 / 127.5).sub_(1.0).expand(-1, 3, -1, -1).contiguous()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                lg = model(xb).float()
            probs_chunks.append(F.softmax(lg, dim=-1).cpu().numpy())
        probs = np.concatenate(probs_chunks, axis=0)
        model_probs[mname] = probs
        b_img = stratified_bootstrap_auc(probs, y_all, False, n_resamples=2000, seed=2026)
        b_pat = stratified_bootstrap_auc(probs, y_all, False, n_resamples=2000, seed=2026, cluster_ids=pid_all)
        cal = _compute_calibration_metrics(probs, y_all, False)
        preds = probs.argmax(axis=1)
        sens_mal = float(((preds == 0) & (y_all == 0)).sum() / max((y_all == 0).sum(), 1))
        spec_ben = float(((preds == 1) & (y_all == 1)).sum() / max((y_all == 1).sum(), 1))
        model_metrics[mname] = {
            "auc": b_img["auc"],
            "ci95_image_bootstrap": [b_img["ci95_low"], b_img["ci95_high"]],
            "ci95_patient_clustered": [b_pat["ci95_low"], b_pat["ci95_high"]],
            "acc": b_img["acc"],
            "bacc": round(50.0 * (sens_mal + spec_ben), 2),
            "malignant_sensitivity": round(100.0 * sens_mal, 2),
            "benign_specificity": round(100.0 * spec_ben, 2),
            **cal,
        }
        print(
            f"  [BUS-BRA | {mname:26s}] AUC={b_img['auc']:.4f} "
            f"(img 95%CI [{b_img['ci95_low']:.4f}, {b_img['ci95_high']:.4f}], "
            f"pat 95%CI [{b_pat['ci95_low']:.4f}, {b_pat['ci95_high']:.4f}]) | ACC={b_img['acc']:.2f}% | bACC={model_metrics[mname]['bacc']:.2f}%",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    paired = {
        "v55_vs_v5": paired_bootstrap_auc_test(model_probs["phase1_zenith_v55_1m2_dr"], model_probs["phase1_zenith_v5_297k"], y_all, False, n_resamples=2000, seed=2026),
        "v55_vs_convnext": paired_bootstrap_auc_test(model_probs["phase1_zenith_v55_1m2_dr"], model_probs["phase1_convnext_mf_251k"], y_all, False, n_resamples=2000, seed=2026),
        "v5_vs_convnext": paired_bootstrap_auc_test(model_probs["phase1_zenith_v5_297k"], model_probs["phase1_convnext_mf_251k"], y_all, False, n_resamples=2000, seed=2026),
    }

    report = {
        "hypothesis": "H6_external_busbra",
        "protocol_doc": "docs/EXTERNAL_VALIDATION_PROTOCOL.md",
        "dataset": {
            "name": "BUS-BRA",
            "doi": "10.5281/zenodo.8231412",
            "license": "CC-BY-4.0",
            "n_images": int(len(y_all)),
            "n_patients": int(len(np.unique(pid_all))),
            "n_benign_class1": int((y_all == 1).sum()),
            "n_malignant_class0": int((y_all == 0).sum()),
            "exact_sha256_overlap_with_breastmnist": hash_overlap,
        },
        "provenance": get_provenance(),
        "models": model_metrics,
        "paired_comparisons": paired,
    }
    save_json(out_dir / "h6_external_busbra.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase A Fast Rigor Audits (H10, H11, H9, H7, H6).")
    parser.add_argument("--data_root", type=str, default="/content/zenith_work/medmnist_224")
    parser.add_argument("--backbone_dir", type=str, default="/content/zenith_work/backbones")
    parser.add_argument("--onnx_cache", type=str, default="/content/zenith_work/onnx_cache")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "benchmarks/medmnist_2d/rigor_audit"))
    parser.add_argument("--only", type=str, default="all", help="Comma-separated subset of: h10_lean,h11_leakage,h9_int8,h7_ood,h6_external")
    parser.add_argument("--cleanup_npz", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    data_root = Path(args.data_root)
    backbone_dir = Path(args.backbone_dir)
    onnx_cache = Path(args.onnx_cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tasks = ["h10_lean", "h11_leakage", "h7_ood", "h6_external", "h9_int8"] if args.only == "all" else [t.strip() for t in args.only.split(",") if t.strip()]
    for t in tasks:
        if t == "h10_lean":
            run_h10_lean(out_dir)
        elif t == "h11_leakage":
            run_h11_leakage(data_root, out_dir, cleanup_npz=args.cleanup_npz)
        elif t == "h7_ood":
            run_h7_ood(data_root, backbone_dir, out_dir, device)
        elif t == "h6_external":
            run_h6_busbra(data_root, backbone_dir, out_dir, device)
        elif t == "h9_int8":
            run_h9_int8(data_root, onnx_cache, out_dir)
        else:
            raise ValueError(f"Unknown task: {t}")


if __name__ == "__main__":
    main()
