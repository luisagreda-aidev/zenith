#!/usr/bin/env python3
"""
Export and verify a single Phase 2 MedMNIST+ specialist checkpoint (.pt) to:
  - FP32 ONNX (`champion_<dataset>_224_fp32.onnx`)
  - Dynamic INT8 ONNX (`champion_<dataset>_224_int8_dyn.onnx`)
  - Deterministic gzipped OTA bundle (`champion_<dataset>_224_int8_dyn.onnx.gz`)

Supports both `zenith` (v5 297K / v5.5 1.23M with bit-for-bit D4 kernel folding)
and `convnext` (ConvNeXt-MedFound 251K), verifying numerical parity in ONNX Runtime CPU.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zenith_core.frontier.multigrid_v5 import (  # noqa: E402
    ConvNeXtMultigridBaseline,
    ZenithMultigridV5Net,
)
from zenith_core.frontier.primitives import DihedralD4EquivariantOp  # noqa: E402


class _StaticD4EvalOp(nn.Module):
    """Bit-for-bit eval folding of `DihedralD4EquivariantOp` into a static depthwise Conv2d."""

    def __init__(self, src: DihedralD4EquivariantOp):
        super().__init__()
        self.dw = nn.Conv2d(
            src.channels,
            src.channels,
            kernel_size=3,
            padding=1,
            groups=src.channels,
            bias=True,
        )
        with torch.no_grad():
            self.dw.weight.copy_(src._d4_orbit_kernels())
            self.dw.bias.copy_(src.bias)
        self.mix = src.mix
        self.norm = src.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.mix(F.silu(self.dw(x))))


def fold_d4_for_export(module: nn.Module) -> None:
    """Recursively replace every `DihedralD4EquivariantOp` with its folded depthwise Conv2d."""
    for name, child in list(module.named_children()):
        if isinstance(child, DihedralD4EquivariantOp):
            setattr(module, name, _StaticD4EvalOp(child))
        else:
            fold_d4_for_export(child)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_deterministic_gzip(src: Path, dst: Path) -> None:
    raw_bytes = src.read_bytes()
    with dst.open("wb") as raw_f:
        with gzip.GzipFile(
            filename=src.name,
            mode="wb",
            fileobj=raw_f,
            compresslevel=9,
            mtime=0,
        ) as gz_f:
            gz_f.write(raw_bytes)
    if gzip.decompress(dst.read_bytes()) != raw_bytes:
        raise AssertionError(f"Gzip round-trip verification failed for {src.name}")


def _onnx_weight_bytes(path: Path) -> int:
    m = onnx.load(str(path))
    return sum(len(t.raw_data) + 4 * len(t.float_data) for t in m.graph.initializer)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


def build_specialist_from_ckpt(ckpt: dict[str, Any]) -> nn.Module:
    arch = str(ckpt["arch"]).lower()
    num_classes = int(ckpt["num_classes"])
    base_dim = int(ckpt["base_dim"])
    if arch == "zenith":
        stage_loops = tuple(int(v) for v in ckpt.get("stage_loops", (2, 3, 4, 4)))
        test_extra_loops = int(ckpt.get("test_extra_loops", 2))
        model: nn.Module = ZenithMultigridV5Net(
            in_channels=3,
            num_classes=num_classes,
            base_dim=base_dim,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            drop_path_rate=0.0,
            dropout=0.0,
            is_multilabel=bool(ckpt.get("is_multilabel", False)),
        )
    elif arch == "convnext":
        model = ConvNeXtMultigridBaseline(
            in_channels=3,
            num_classes=num_classes,
            base_dim=base_dim,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unsupported specialist architecture: {arch}")

    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def infer_family_id(ckpt: dict[str, Any]) -> str:
    arch = str(ckpt["arch"]).lower()
    if arch == "convnext":
        return "convnext_mf_251k"
    if int(ckpt["base_dim"]) >= 40:
        return "zenith_v55_1m2_dr"
    return "zenith_v5_297k"


def export_specialist_checkpoint(
    ckpt_path: str | Path,
    out_dir: str | Path,
    stem_prefix: str = "champion",
    opset_version: int = 17,
    fp32_tol: float = 2e-4,
) -> dict[str, Any]:
    """Export a saved Phase 2 specialist `.pt` file into verified FP32, INT8, and `.onnx.gz`."""
    ckpt_file = Path(ckpt_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    ds_name = str(ckpt["dataset"]).lower()
    arch = str(ckpt["arch"]).lower()
    num_classes = int(ckpt["num_classes"])
    family_id = infer_family_id(ckpt)

    torch.manual_seed(2026)
    probe_pt = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    probe_np = probe_pt.numpy()

    ref_model = build_specialist_from_ckpt(ckpt)
    with torch.no_grad():
        ref_out = ref_model(probe_pt)
        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]
        ref_np = ref_out.numpy()

    export_model = build_specialist_from_ckpt(ckpt)
    if arch == "zenith":
        fold_d4_for_export(export_model)

    stem = f"{stem_prefix}_{ds_name}_224"
    fp32_path = target_dir / f"{stem}_fp32.onnx"
    int8_path = target_dir / f"{stem}_int8_dyn.onnx"
    gz_path = target_dir / f"{stem}_int8_dyn.onnx.gz"

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["image"],
        "output_names": ["logits"],
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.no_grad():
            torch.onnx.export(export_model, probe_pt, str(fp32_path), **export_kwargs)

    # Guarantee single self-contained ONNX file (no external `.onnx.data` sidecar for web/APK).
    onnx_m = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_m)
    ext_data = fp32_path.with_name(fp32_path.name + ".data")
    if ext_data.exists():
        onnx.save_model(onnx_m, str(fp32_path), save_as_external_data=False)
        ext_data.unlink()

    init_names = {t.name for t in onnx_m.graph.initializer}
    dyn_exclude = [
        n.name
        for n in onnx_m.graph.node
        if n.op_type in ("Conv", "MatMul", "Gemm")
        and (len(n.input) < 2 or n.input[1] not in init_names)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=dyn_exclude,
        )

    write_deterministic_gzip(int8_path, gz_path)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
    out_fp32 = sess_fp32.run(None, {sess_fp32.get_inputs()[0].name: probe_np})[0]
    if out_fp32.shape != (1, num_classes) or not np.all(np.isfinite(out_fp32)):
        raise AssertionError(f"Invalid FP32 ONNX output for {stem}: shape={out_fp32.shape}")
    fp32_max_diff = float(np.max(np.abs(ref_np - out_fp32)))
    if fp32_max_diff > fp32_tol:
        raise AssertionError(
            f"FP32 ONNX fidelity error for {stem}: max_abs_diff={fp32_max_diff:.3e} > {fp32_tol:.1e}"
        )

    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])
    out_int8 = sess_int8.run(None, {sess_int8.get_inputs()[0].name: probe_np})[0]
    if out_int8.shape != (1, num_classes) or not np.all(np.isfinite(out_int8)):
        raise AssertionError(f"Invalid INT8 ONNX output for {stem}: shape={out_int8.shape}")
    int8_cos = _cosine_sim(ref_np, out_int8)

    metadata = {
        "dataset": ds_name,
        "family_id": family_id,
        "arch": arch,
        "model_label": str(ckpt.get("model_label", family_id)),
        "seed": int(ckpt["seed"]),
        "num_classes": num_classes,
        "is_multilabel": bool(ckpt.get("is_multilabel", False)),
        "base_dim": int(ckpt["base_dim"]),
        "stage_loops": [int(v) for v in ckpt.get("stage_loops", (2, 2, 2, 2))],
        "test_extra_loops": int(ckpt.get("test_extra_loops", 0)),
        "domain_rand": bool(ckpt.get("domain_rand", False)),
        "params": int(ckpt.get("params", sum(p.numel() for p in ref_model.parameters()))),
        "best_val_auc": float(ckpt.get("best_val_auc", 0.0)),
        "selected_tta": str(ckpt.get("selected_tta", "raw_224")),
        "test_raw_auc": float(ckpt.get("test_raw_auc", 0.0)),
        "test_tta_auc": float(ckpt.get("test_tta_auc", 0.0)),
        "test_tta_acc": float(ckpt.get("test_tta_acc", 0.0)),
        "fp32_file": f"onnx/champions_phase2/{fp32_path.name}",
        "fp32_local_path": str(fp32_path),
        "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
        "fp32_weights_kb": round(_onnx_weight_bytes(fp32_path) / 1024.0, 1),
        "fp32_max_abs_diff": float(f"{fp32_max_diff:.3e}"),
        "fp32_sha256": sha256_file(fp32_path),
        "int8_file": f"onnx/champions_phase2/{int8_path.name}",
        "int8_local_path": str(int8_path),
        "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 1),
        "int8_weights_kb": round(_onnx_weight_bytes(int8_path) / 1024.0, 1),
        "int8_cosine_sim": round(int8_cos, 6),
        "ota_gzip_file": f"onnx/champions_phase2/{gz_path.name}",
        "ota_gzip_local_path": str(gz_path),
        "ota_gzip_kb": round(gz_path.stat().st_size / 1024.0, 1),
        "pytorch_file": f"pytorch/champions_phase2/{ckpt_file.name}",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    print(
        f"[ONNX OK] {ds_name:14s} ({family_id:17s} s{metadata['seed']}) | "
        f"FP32={metadata['fp32_size_kb']:6.1f} KB (diff={fp32_max_diff:.2e}) | "
        f"INT8={metadata['int8_size_kb']:6.1f} KB (OTA={metadata['ota_gzip_kb']:5.1f} KB, cos={int8_cos:.4f}) | "
        f"Test TTA AUC={metadata['test_tta_auc']:.4f} (ACC={metadata['test_tta_acc']:.2f}%)",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Phase 2 specialist checkpoint (.pt) to verified ONNX.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to saved Phase 2 specialist .pt checkpoint.")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for ONNX artifacts.")
    parser.add_argument("--stem_prefix", type=str, default="champion", help="Filename prefix (default: champion).")
    parser.add_argument("--json_out", type=str, default="", help="Optional path to write JSON export report.")
    args = parser.parse_args()

    meta = export_specialist_checkpoint(args.ckpt, args.out_dir, stem_prefix=args.stem_prefix)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
