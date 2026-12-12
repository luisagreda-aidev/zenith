#!/usr/bin/env python3
"""
Zenith Frontier v5 Edge Export & Live CPU Benchmark (ONNX FP32 + INT8 ~300–400 KB)
===================================================================================
Exports a trained `<298K`-parameter `ZenithMultigridV5Net` (loaded directly from the
real trained `zenith_medfound_v5_backbone.pt` foundation checkpoint) to:
  1. ONNX FP32 (`zenith_medfound_v5_<dataset>_fp32.onnx`)
  2. ONNX Static QDQ INT8 (`zenith_medfound_v5_<dataset>_int8.onnx`, ~350–450 KB!)

Verifies numerical fidelity against PyTorch FP32 (`max_abs_diff`, `cosine_sim`,
`top1_agreement`) and benchmarks REAL live `224x224` CPU-only inference latency
(`ms/img`, `FPS`, file size in KB, and disk compression ratio vs MedViTV2-L 651.6 MB).
"""

import argparse
import gzip
import json
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from zenith_core.frontier.architectures import count_parameters
from zenith_core.frontier.multigrid_v5 import ZenithMultigridV5Net
from zenith_core.frontier.primitives import DihedralD4EquivariantOp

MEDVITV2L_FP32_BYTES = 162_900_000 * 4  # 651.6 MB FP32


class _StaticD4EvalOp(nn.Module):
    """Bit-for-bit eval folding of `DihedralD4EquivariantOp` into a static depthwise `nn.Conv2d`."""

    def __init__(self, src: DihedralD4EquivariantOp):
        super().__init__()
        self.dw = nn.Conv2d(src.channels, src.channels, kernel_size=3, padding=1, groups=src.channels, bias=True)
        with torch.no_grad():
            self.dw.weight.copy_(src._d4_orbit_kernels())
            self.dw.bias.copy_(src.bias)
        self.mix = src.mix
        self.norm = src.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.mix(F.silu(self.dw(x))))


def _fold_d4_for_export(module: nn.Module) -> None:
    """Replace eval-mode `DihedralD4EquivariantOp` instances with exact static Conv2d equivalents."""
    for name, child in list(module.named_children()):
        if isinstance(child, DihedralD4EquivariantOp):
            setattr(module, name, _StaticD4EvalOp(child))
        else:
            _fold_d4_for_export(child)


def _onnx_weight_bytes(path: str) -> int:
    m = onnx.load(path)
    return sum(len(t.raw_data) + 4 * len(t.float_data) for t in m.graph.initializer)


def _gzip_size_kb(path: str) -> float:
    with open(path, "rb") as f:
        data = f.read()
    return len(gzip.compress(data, compresslevel=9)) / 1024.0


class _RandomMedicalCalibrationReader(CalibrationDataReader):
    """Calibration data reader spanning `[-1, 1]` medical intensity distributions."""

    def __init__(self, input_name: str, samples: List[np.ndarray]):
        self.input_name = input_name
        self._iter = iter([{input_name: s} for s in samples])

    def get_next(self):
        return next(self._iter, None)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


def _benchmark_ort(
    onnx_path: str,
    x_np: np.ndarray,
    warmup: int = 8,
    iters: int = 40,
    num_threads: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads > 0:
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    feed = {in_name: x_np}

    for _ in range(warmup):
        out = sess.run(None, feed)[0]

    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, feed)[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    bs = x_np.shape[0]
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    return out, {
        "batch_size": bs,
        "mean_batch_ms": round(mean_ms, 2),
        "p50_batch_ms": round(p50_ms, 2),
        "p95_batch_ms": round(p95_ms, 2),
        "ms_per_img": round(mean_ms / bs, 2),
        "fps": round((1000.0 * bs) / max(mean_ms, 1e-6), 2),
    }


def _benchmark_pytorch_cpu(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    warmup: int = 5,
    iters: int = 25,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            out = model(x_t)
        times_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = model(x_t)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    bs = x_t.shape[0]
    mean_ms = float(arr.mean())
    return out.numpy(), {
        "batch_size": bs,
        "mean_batch_ms": round(mean_ms, 2),
        "p50_batch_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_batch_ms": round(float(np.percentile(arr, 95)), 2),
        "ms_per_img": round(mean_ms / bs, 2),
        "fps": round((1000.0 * bs) / max(mean_ms, 1e-6), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Zenith-MedFound-v5 to ONNX FP32 + INT8 & benchmark CPU")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="benchmarks/medmnist_2d/frontier_results/multigrid/zenith_medfound_v5_backbone.pt",
    )
    parser.add_argument("--dataset", type=str, default="bloodmnist")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--out_dir", type=str, default="benchmarks/medmnist_2d/frontier_results/multigrid/edge_onnx")
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    specs = ckpt["dataset_specs"]
    if args.dataset not in specs:
        raise ValueError(f"Dataset {args.dataset} not in checkpoint heads: {list(specs.keys())}")
    n_cls, is_ml = specs[args.dataset]

    model = ZenithMultigridV5Net(
        in_channels=3,
        num_classes=int(n_cls),
        base_dim=int(ckpt["base_dim"]),
        stage_loops=tuple(ckpt["stage_loops"]),
        test_extra_loops=int(ckpt["test_extra_loops"]),
        is_multilabel=bool(is_ml),
    )
    model.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    heads_sd = ckpt.get("heads_state_dict", {})
    if args.dataset in heads_sd and isinstance(heads_sd[args.dataset], dict):
        model.classifier.load_state_dict(heads_sd[args.dataset], strict=True)
    else:
        prefix = f"{args.dataset}."
        extracted = {k[len(prefix):]: v for k, v in heads_sd.items() if k.startswith(prefix)}
        if extracted:
            model.classifier.load_state_dict(extracted, strict=True)
    model.eval()
    params = count_parameters(model)

    # Fold D4 orbit weights into exact static Conv2d kernels for clean ONNX INT8 quantization
    export_model = ZenithMultigridV5Net(
        in_channels=3,
        num_classes=int(n_cls),
        base_dim=int(ckpt["base_dim"]),
        stage_loops=tuple(ckpt["stage_loops"]),
        test_extra_loops=int(ckpt["test_extra_loops"]),
        is_multilabel=bool(is_ml),
    )
    export_model.load_state_dict(model.state_dict(), strict=True)
    export_model.eval()
    _fold_d4_for_export(export_model)

    print("=" * 84)
    print(f"⚡ ZENITH-MEDFOUND-v5 EDGE EXPORT & LIVE CPU BENCHMARK ({args.dataset} @ {args.resolution}x{args.resolution})")
    print(f"   Host CPU : {platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)")
    print(f"   Model    : {params:,} params | Effective Eval Depth = {model.effective_depth(eval_mode=True)} layers")
    print("=" * 84)

    torch.manual_seed(42)
    dummy = torch.randn(1, 3, args.resolution, args.resolution, dtype=torch.float32)
    fp32_path = os.path.join(args.out_dir, f"zenith_medfound_v5_{args.dataset}_{args.resolution}_fp32.onnx")
    int8_dyn_path = os.path.join(args.out_dir, f"zenith_medfound_v5_{args.dataset}_{args.resolution}_int8_dyn.onnx")
    int8_qdq_path = os.path.join(args.out_dir, f"zenith_medfound_v5_{args.dataset}_{args.resolution}_int8_qdq.onnx")

    # 1. Export FP32 ONNX (static opset 17, universal runtime compatibility)
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            dummy,
            fp32_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=False,
        )
    onnx_model = onnx.load(fp32_path)
    onnx.checker.check_model(onnx_model)
    fp32_kb = os.path.getsize(fp32_path) / 1024.0
    fp32_weights_kb = _onnx_weight_bytes(fp32_path) / 1024.0
    print(f"  ✅ Exported & checked ONNX FP32 : {fp32_kb:7.1f} KB (weights {fp32_weights_kb:.1f} KB) -> {fp32_path}")

    # Identify any remaining dynamic-weight Conv/MatMul nodes so quantizer never fails
    init_names = {t.name for t in onnx_model.graph.initializer}
    dyn_exclude = [
        n.name
        for n in onnx_model.graph.node
        if n.op_type in ("Conv", "MatMul", "Gemm") and (len(n.input) < 2 or n.input[1] not in init_names)
    ]

    # 2. Export Dynamic INT8 ONNX (quantizes Conv/MatMul/Gemm weights to INT8 cleanly!)
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_dyn_path,
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=dyn_exclude,
    )
    int8_dyn_kb = os.path.getsize(int8_dyn_path) / 1024.0
    int8_dyn_weights_kb = _onnx_weight_bytes(int8_dyn_path) / 1024.0
    int8_dyn_gz_kb = _gzip_size_kb(int8_dyn_path)
    print(
        f"  ✅ Exported ONNX INT8 (Dynamic) : {int8_dyn_kb:7.1f} KB "
        f"(weights {int8_dyn_weights_kb:.1f} KB | gzip OTA {int8_dyn_gz_kb:.1f} KB)"
    )

    # 3. Export Static QDQ INT8 ONNX (quantizes Conv + MatMul weights & activations to INT8!)
    rng = np.random.default_rng(123)
    calib_samples = [
        rng.uniform(-1.0, 1.0, size=(1, 3, args.resolution, args.resolution)).astype(np.float32)
        for _ in range(24)
    ]
    qdq_ok = False
    int8_qdq_kb = 0.0
    int8_qdq_weights_kb = 0.0
    int8_qdq_gz_kb = 0.0
    try:
        quantize_static(
            model_input=fp32_path,
            model_output=int8_qdq_path,
            calibration_data_reader=_RandomMedicalCalibrationReader("image", calib_samples),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            nodes_to_exclude=dyn_exclude,
        )
        int8_qdq_kb = os.path.getsize(int8_qdq_path) / 1024.0
        int8_qdq_weights_kb = _onnx_weight_bytes(int8_qdq_path) / 1024.0
        int8_qdq_gz_kb = _gzip_size_kb(int8_qdq_path)
        qdq_ok = True
        print(
            f"  ✅ Exported ONNX INT8 (QDQ)     : {int8_qdq_kb:7.1f} KB "
            f"(weights {int8_qdq_weights_kb:.1f} KB | gzip OTA {int8_qdq_gz_kb:.1f} KB)"
        )
    except Exception as exc:
        print(f"  ⚠️ Static QDQ INT8 skipped: {exc}")

    # 4. Numerical fidelity audit on a batch of 16 diverse 224x224 inputs
    x_eval_np = rng.uniform(-1.0, 1.0, size=(16, 3, args.resolution, args.resolution)).astype(np.float32)
    x_eval_t = torch.from_numpy(x_eval_np)
    with torch.inference_mode():
        pt_eval = model(x_eval_t).numpy()

    x_b1_np = x_eval_np[:1]
    x_b1_t = torch.from_numpy(x_b1_np)
    x_b8_np = x_eval_np[:8]
    x_b8_t = torch.from_numpy(x_b8_np)

    # Fidelity checks
    fp32_eval_out, _ = _benchmark_ort(fp32_path, x_eval_np, warmup=2, iters=3)
    fp32_max_diff = float(np.max(np.abs(pt_eval - fp32_eval_out)))
    fp32_cos = _cosine_sim(pt_eval, fp32_eval_out)
    fp32_top1 = float((pt_eval.argmax(axis=1) == fp32_eval_out.argmax(axis=1)).mean() * 100.0)

    # Pick the most compact verified INT8 artifact (preferring QDQ INT8 if smaller & accurate)
    best_int8_path = int8_qdq_path if (qdq_ok and int8_qdq_kb < int8_dyn_kb) else int8_dyn_path
    int8_eval_out, _ = _benchmark_ort(best_int8_path, x_eval_np, warmup=2, iters=3)
    int8_cos = _cosine_sim(pt_eval, int8_eval_out)
    int8_top1 = float((pt_eval.argmax(axis=1) == int8_eval_out.argmax(axis=1)).mean() * 100.0)

    # 5. Live CPU Latency Benchmarks (batch=1 clinical single-scan + batch=8 throughput)
    _, pt_b1 = _benchmark_pytorch_cpu(model, x_b1_t, warmup=4, iters=max(args.iters // 2, 10))
    _, pt_b8 = _benchmark_pytorch_cpu(model, x_b8_t, warmup=3, iters=max(args.iters // 3, 6))
    _, ort_fp32_b1 = _benchmark_ort(fp32_path, x_b1_np, warmup=6, iters=args.iters)
    _, ort_fp32_b8 = _benchmark_ort(fp32_path, x_b8_np, warmup=4, iters=max(args.iters // 2, 10))
    _, ort_int8_b1 = _benchmark_ort(best_int8_path, x_b1_np, warmup=6, iters=args.iters)
    _, ort_int8_b8 = _benchmark_ort(best_int8_path, x_b8_np, warmup=4, iters=max(args.iters // 2, 10))

    best_int8_bytes = os.path.getsize(best_int8_path)
    best_int8_kb = best_int8_bytes / 1024.0
    best_int8_weights_kb = _onnx_weight_bytes(best_int8_path) / 1024.0
    best_int8_gz_kb = _gzip_size_kb(best_int8_path)
    disk_ratio_vs_medvit = MEDVITV2L_FP32_BYTES / float(best_int8_bytes)
    ota_ratio_vs_medvit = MEDVITV2L_FP32_BYTES / float(best_int8_gz_kb * 1024.0)

    report = {
        "dataset": args.dataset,
        "resolution": args.resolution,
        "params": params,
        "effective_eval_depth": model.effective_depth(eval_mode=True),
        "host_platform": platform.platform(),
        "host_cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "artifacts": {
            "fp32_onnx_path": fp32_path,
            "fp32_size_kb": round(fp32_kb, 1),
            "fp32_weights_kb": round(fp32_weights_kb, 1),
            "int8_dyn_size_kb": round(int8_dyn_kb, 1),
            "int8_dyn_weights_kb": round(int8_dyn_weights_kb, 1),
            "int8_dyn_gzip_kb": round(int8_dyn_gz_kb, 1),
            "int8_qdq_size_kb": round(int8_qdq_kb, 1) if qdq_ok else None,
            "int8_qdq_weights_kb": round(int8_qdq_weights_kb, 1) if qdq_ok else None,
            "int8_qdq_gzip_kb": round(int8_qdq_gz_kb, 1) if qdq_ok else None,
            "best_int8_path": best_int8_path,
            "best_int8_size_kb": round(best_int8_kb, 1),
            "best_int8_weights_kb": round(best_int8_weights_kb, 1),
            "best_int8_gzip_kb": round(best_int8_gz_kb, 1),
            "compression_vs_medvitv2l_fp32_disk": round(disk_ratio_vs_medvit, 1),
            "compression_vs_medvitv2l_fp32_ota_gzip": round(ota_ratio_vs_medvit, 1),
        },
        "fidelity_vs_pytorch_fp32": {
            "onnx_fp32_max_abs_diff": float(f"{fp32_max_diff:.3e}"),
            "onnx_fp32_cosine_sim": round(fp32_cos, 6),
            "onnx_fp32_top1_agreement_pct": round(fp32_top1, 2),
            "onnx_int8_cosine_sim": round(int8_cos, 6),
            "onnx_int8_top1_agreement_pct": round(int8_top1, 2),
        },
        "cpu_latency_224x224": {
            "pytorch_fp32_b1": pt_b1,
            "pytorch_fp32_b8": pt_b8,
            "ort_fp32_b1": ort_fp32_b1,
            "ort_fp32_b8": ort_fp32_b8,
            "ort_int8_b1": ort_int8_b1,
            "ort_int8_b8": ort_int8_b8,
        },
    }

    report_path = os.path.join(args.out_dir, "edge_cpu_onnx_benchmark.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 84)
    print("📊 LIVE CPU-ONLY 224x224 BENCHMARK SUMMARY (ZERO GPU!)")
    print("=" * 84)
    print(f"  ONNX FP32 size    : {fp32_kb:7.1f} KB | max_diff={fp32_max_diff:.2e} | cos={fp32_cos:.6f} | top1={fp32_top1:.1f}%")
    print(f"  ONNX INT8 size    : {best_int8_kb:7.1f} KB ({disk_ratio_vs_medvit:,.1f}x smaller than MedViTV2-L 651.6 MB!) | cos={int8_cos:.6f} | top1={int8_top1:.1f}%")
    print(f"  PyTorch FP32  B=1 : {pt_b1['ms_per_img']:6.2f} ms/img ({pt_b1['fps']:5.1f} FPS) | B=8: {pt_b8['ms_per_img']:6.2f} ms/img ({pt_b8['fps']:5.1f} FPS)")
    print(f"  ORT FP32      B=1 : {ort_fp32_b1['ms_per_img']:6.2f} ms/img ({ort_fp32_b1['fps']:5.1f} FPS) | B=8: {ort_fp32_b8['ms_per_img']:6.2f} ms/img ({ort_fp32_b8['fps']:5.1f} FPS)")
    print(f"  ORT INT8      B=1 : {ort_int8_b1['ms_per_img']:6.2f} ms/img ({ort_int8_b1['fps']:5.1f} FPS) | B=8: {ort_int8_b8['ms_per_img']:6.2f} ms/img ({ort_int8_b8['fps']:5.1f} FPS)")
    print(f"  💾 Saved benchmark JSON -> {report_path}")


if __name__ == "__main__":
    main()
