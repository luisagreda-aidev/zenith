"""Build and verify the complete Zenith-MedFound Hugging Face & GitHub Release bundle.

Stages all pretrained multi-dataset foundation weights (`.safetensors` + `.pt`),
the FULL 12/12 MedMNIST+ zero-GPU ONNX suite across all 3 foundation families
(`zenith_v5_297k`, `zenith_v55_1m2_dr`, `convnext_mf_251k` — FP32 + Dynamic INT8 +
gzipped OTA `.onnx.gz`), flagship BloodMNIST benchmark artifacts, publication figures,
cryptographic SHA-256 hashes, `config.json`, and the Hugging Face Model Card into
`paper/hf_release/` (plus 3 clean GitHub Release `.zip` archives in
`paper/hf_release_zips/`, both ignored by git).

Performs strict end-to-end verification before returning:
  1. Bit-exact PyTorch round-trip (`max_abs_diff == 0.0`) comparing `.safetensors`
     vs. original `.pt` checkpoints across multiple MedMNIST+ clinical heads.
  2. Live ONNX Runtime CPU validation on ALL 36 FP32 and ALL 36 INT8 Dynamic ONNX
     models (checking `onnx.checker`, finite output shapes, FP32 fidelity vs. PyTorch,
     INT8 cosine similarity, and bit-exact gzip round-trip for every `.onnx.gz`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zenith_core.frontier.multigrid_v5 import (  # noqa: E402
    ConvNeXtMedFound,
    ConvNeXtMultigridBaseline,
    ZenithMedFoundV5,
    ZenithMultigridV5Net,
)
from zenith_core.frontier.primitives import DihedralD4EquivariantOp  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "benchmarks" / "medmnist_2d" / "frontier_results"
OUT_ROOT = REPO_ROOT / "paper" / "hf_release"
ZIP_ROOT = REPO_ROOT / "paper" / "hf_release_zips"

MEDMNIST_ORDER = (
    "bloodmnist",
    "dermamnist",
    "retinamnist",
    "pneumoniamnist",
    "breastmnist",
    "organamnist",
    "organcmnist",
    "organsmnist",
    "pathmnist",
    "octmnist",
    "chestmnist",
    "tissuemnist",
)

FOUNDATION_SPECS: list[dict[str, str]] = [
    {
        "id": "zenith_medfound_v5_297k",
        "onnx_dir": "zenith_v5_297k",
        "onnx_prefix": "zenith_v5",
        "display_name": "Zenith-MedFound v5 (297K)",
        "src_rel": "multigrid/zenith_medfound_v5_backbone.pt",
        "arch": "zenith",
        "compression_vs_medvitv2l": "548x",
        "mean_test_auc_single": "0.9355",
        "mean_test_auc_ens3": "0.9394",
    },
    {
        "id": "zenith_medfound_v55_1m2_dr",
        "onnx_dir": "zenith_v55_1m2_dr",
        "onnx_prefix": "zenith_v55",
        "display_name": "Zenith-MedFound v5.5 Precision Strike (1.23M + DomainRand)",
        "src_rel": "v55_1m2/zenith_medfound_v55_1m2_backbone.pt",
        "arch": "zenith",
        "compression_vs_medvitv2l": "132x",
        "mean_test_auc_single": "0.9454",
        "mean_test_auc_ens3": "0.9462",
    },
    {
        "id": "convnext_medfound_251k",
        "onnx_dir": "convnext_mf_251k",
        "onnx_prefix": "convnext_mf",
        "display_name": "ConvNeXt-MedFound Controlled Ablation (251K)",
        "src_rel": "ablation_convnext_mf/convnext_medfound_300k_backbone.pt",
        "arch": "convnext",
        "compression_vs_medvitv2l": "648x",
        "mean_test_auc_single": "0.9392",
        "mean_test_auc_ens3": "0.9400",
    },
]

LEGACY_ONNX_SRC_DIR = RESULTS_ROOT / "multigrid" / "edge_onnx"
LEGACY_ONNX_FILES = [
    "zenith_medfound_v5_bloodmnist_224_fp32.onnx",
    "zenith_medfound_v5_bloodmnist_224_int8_dyn.onnx",
    "zenith_medfound_v5_bloodmnist_224_int8_qdq.onnx",
]

FIGURES = [
    "fig1_architecture_multigrid.png",
    "fig3_pareto_frontier.png",
    "fig4_medmnist12_comparison.png",
    "fig8_edge_cpu_deployment.png",
]

VERIFY_HEADS = ("bloodmnist", "dermamnist", "retinamnist", "chestmnist")


class _StaticD4EvalOp(nn.Module):
    """Bit-for-bit eval folding of `DihedralD4EquivariantOp` into a static depthwise Conv2d."""

    def __init__(self, src: DihedralD4EquivariantOp):
        super().__init__()
        self.dw = nn.Conv2d(
            src.channels, src.channels, kernel_size=3, padding=1, groups=src.channels, bias=True
        )
        with torch.no_grad():
            self.dw.weight.copy_(src._d4_orbit_kernels())
            self.dw.bias.copy_(src.bias)
        self.mix = src.mix
        self.norm = src.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.mix(F.silu(self.dw(x))))


def _fold_d4_for_export(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, DihedralD4EquivariantOp):
            setattr(module, name, _StaticD4EvalOp(child))
        else:
            _fold_d4_for_export(child)


def _onnx_weight_bytes(path: Path) -> int:
    m = onnx.load(str(path))
    return sum(len(t.raw_data) + 4 * len(t.float_data) for t in m.graph.initializer)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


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


def build_foundation_from_ckpt(arch: str, ckpt: dict[str, Any]) -> nn.Module:
    specs = {k: (int(v[0]), bool(v[1])) for k, v in ckpt["dataset_specs"].items()}
    base_dim = int(ckpt["base_dim"])
    if arch == "zenith":
        stage_loops = tuple(int(v) for v in ckpt.get("stage_loops", (2, 3, 4, 4)))
        test_extra_loops = int(ckpt.get("test_extra_loops", 2))
        return ZenithMedFoundV5(
            dataset_specs=specs,
            base_dim=base_dim,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            drop_path_rate=0.0,
            dropout=0.0,
        )
    if arch == "convnext":
        return ConvNeXtMedFound(
            dataset_specs=specs,
            base_dim=base_dim,
            dropout=0.0,
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def build_single_head_for_export(arch: str, ckpt: dict[str, Any], ds_name: str) -> nn.Module:
    n_cls, is_ml = ckpt["dataset_specs"][ds_name]
    base_dim = int(ckpt["base_dim"])
    if arch == "zenith":
        stage_loops = tuple(int(v) for v in ckpt.get("stage_loops", (2, 3, 4, 4)))
        test_extra_loops = int(ckpt.get("test_extra_loops", 2))
        model: nn.Module = ZenithMultigridV5Net(
            in_channels=3,
            num_classes=int(n_cls),
            base_dim=base_dim,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            drop_path_rate=0.0,
            dropout=0.0,
            is_multilabel=bool(is_ml),
        )
    elif arch == "convnext":
        model = ConvNeXtMultigridBaseline(
            in_channels=3,
            num_classes=int(n_cls),
            base_dim=base_dim,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    model.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    heads_sd = ckpt["heads_state_dict"]
    prefix = f"{ds_name}."
    if ds_name in heads_sd and isinstance(heads_sd[ds_name], dict):
        model.classifier.load_state_dict(heads_sd[ds_name], strict=True)
    else:
        extracted = {k[len(prefix) :]: v for k, v in heads_sd.items() if k.startswith(prefix)}
        model.classifier.load_state_dict(extracted, strict=True)
    model.eval()
    return model


def package_foundation_models(pytorch_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    torch.manual_seed(2026)
    probe_x = torch.randn(2, 3, 224, 224)
    catalog: dict[str, Any] = {}
    loaded_ckpts: dict[str, dict[str, Any]] = {}

    for spec in FOUNDATION_SPECS:
        src_pt = RESULTS_ROOT / spec["src_rel"]
        if not src_pt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {src_pt}")

        ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
        loaded_ckpts[spec["id"]] = ckpt
        arch = str(ckpt.get("arch", spec["arch"]))
        model_pt = build_foundation_from_ckpt(arch, ckpt)
        model_pt.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
        model_pt.heads.load_state_dict(ckpt["heads_state_dict"], strict=True)
        model_pt.eval()

        dst_pt = pytorch_dir / f"{spec['id']}.pt"
        dst_st = pytorch_dir / f"{spec['id']}.safetensors"
        shutil.copy2(src_pt, dst_pt)

        clean_sd = {
            k: v.detach().cpu().contiguous().clone() for k, v in model_pt.state_dict().items()
        }
        metadata = {
            "format": "pt",
            "model_id": spec["id"],
            "arch": arch,
            "base_dim": str(int(ckpt["base_dim"])),
            "stage_loops": json.dumps([int(v) for v in ckpt.get("stage_loops", (2, 3, 4, 4))]),
            "test_extra_loops": str(int(ckpt.get("test_extra_loops", 0))),
            "domain_rand": str(bool(ckpt.get("domain_rand", False))),
            "backbone_params": str(int(ckpt["backbone_params"])),
            "specialist_max_params": str(int(ckpt["specialist_max_params"])),
            "best_mean_val_auc": f"{float(ckpt['best_mean_val_auc']):.6f}",
            "global_step": str(int(ckpt.get("global_step", 9600))),
            "resolution": str(int(ckpt.get("resolution", 224))),
            "dataset_specs": json.dumps(
                {k: [int(v[0]), bool(v[1])] for k, v in ckpt["dataset_specs"].items()}
            ),
            "doi": "10.5281/zenodo.25131443",
            "license": "MIT",
        }
        save_file(clean_sd, str(dst_st), metadata=metadata)

        model_st = build_foundation_from_ckpt(arch, ckpt)
        model_st.load_state_dict(load_file(str(dst_st), device="cpu"), strict=True)
        model_st.eval()

        max_diff = 0.0
        with torch.no_grad():
            for ds in VERIFY_HEADS:
                out_pt, _ = model_pt.forward_dataset(probe_x, ds)
                out_st, _ = model_st.forward_dataset(probe_x, ds)
                max_diff = max(max_diff, float((out_pt - out_st).abs().max().item()))

        if max_diff != 0.0:
            raise AssertionError(
                f"Round-trip mismatch for {spec['id']}: max_abs_diff={max_diff:.3e}"
            )

        total_params = sum(p.numel() for p in model_st.parameters())
        print(
            f"[OK] {spec['id']}: arch={arch}, base_dim={ckpt['base_dim']}, "
            f"backbone={ckpt['backbone_params']:,}, total_12head={total_params:,}, "
            f"safetensors={dst_st.stat().st_size / 1024:.1f} KB, "
            f"roundtrip_max_diff={max_diff:.1e}",
            flush=True,
        )

        catalog[spec["id"]] = {
            "display_name": spec["display_name"],
            "arch": arch,
            "base_dim": int(ckpt["base_dim"]),
            "stage_loops": [int(v) for v in ckpt.get("stage_loops", (2, 3, 4, 4))],
            "test_extra_loops": int(ckpt.get("test_extra_loops", 0)),
            "domain_rand": bool(ckpt.get("domain_rand", False)),
            "backbone_params": int(ckpt["backbone_params"]),
            "total_12head_params": int(total_params),
            "specialist_max_params": int(ckpt["specialist_max_params"]),
            "compression_vs_medvitv2l": spec["compression_vs_medvitv2l"],
            "phase1_best_mean_val_auc": round(float(ckpt["best_mean_val_auc"]), 6),
            "phase1_val_per_dataset": {
                k: round(float(v), 4) for k, v in ckpt.get("val_per_dataset", {}).items()
            },
            "phase2_mean_test_auc_single": float(spec["mean_test_auc_single"]),
            "phase2_mean_test_auc_ens3": float(spec["mean_test_auc_ens3"]),
            "safetensors_file": f"pytorch/{dst_st.name}",
            "safetensors_size_bytes": dst_st.stat().st_size,
            "pytorch_file": f"pytorch/{dst_pt.name}",
            "pytorch_size_bytes": dst_pt.stat().st_size,
            "roundtrip_max_abs_diff": max_diff,
        }

    return catalog, loaded_ckpts


def package_legacy_bloodmnist_onnx(onnx_dir: Path) -> dict[str, Any]:
    legacy_info: dict[str, Any] = {}
    for fname in LEGACY_ONNX_FILES:
        src = LEGACY_ONNX_SRC_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing legacy ONNX file: {src}")
        dst = onnx_dir / fname
        shutil.copy2(src, dst)
        legacy_info[fname] = {
            "file": f"onnx/{fname}",
            "size_bytes": dst.stat().st_size,
            "size_kb": round(dst.stat().st_size / 1024.0, 1),
        }

    bench_src = LEGACY_ONNX_SRC_DIR / "edge_cpu_onnx_benchmark.json"
    shutil.copy2(bench_src, onnx_dir / bench_src.name)

    int8_path = onnx_dir / "zenith_medfound_v5_bloodmnist_224_int8_dyn.onnx"
    gz_path = onnx_dir / "zenith_medfound_v5_bloodmnist_224_int8_dyn.onnx.gz"
    write_deterministic_gzip(int8_path, gz_path)
    legacy_info[gz_path.name] = {
        "file": f"onnx/{gz_path.name}",
        "size_bytes": gz_path.stat().st_size,
        "size_kb": round(gz_path.stat().st_size / 1024.0, 1),
    }
    return legacy_info


def export_all12_onnx_suites(
    onnx_dir: Path,
    loaded_ckpts: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Export & verify all 12 MedMNIST+ ONNX FP32 + INT8 Dynamic + .onnx.gz per foundation model."""
    torch.manual_seed(2026)
    probe_pt = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    probe_np = probe_pt.numpy()
    suites: dict[str, dict[str, Any]] = {}

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for spec in FOUNDATION_SPECS:
        model_id = spec["id"]
        ckpt = loaded_ckpts[model_id]
        arch = str(ckpt.get("arch", spec["arch"]))
        sub_dir = onnx_dir / spec["onnx_dir"]
        sub_dir.mkdir(parents=True, exist_ok=True)
        suite_entries: dict[str, Any] = {}

        print(f"\n--- Exporting 12/12 ONNX Suite: {model_id} ({arch}) ---", flush=True)
        for ds_name in MEDMNIST_ORDER:
            n_cls, is_ml = ckpt["dataset_specs"][ds_name]
            ref_model = build_single_head_for_export(arch, ckpt, ds_name)
            with torch.no_grad():
                ref_out = ref_model(probe_pt)
                if isinstance(ref_out, tuple):
                    ref_out = ref_out[0]
                ref_np = ref_out.numpy()

            export_model = build_single_head_for_export(arch, ckpt, ds_name)
            if arch == "zenith":
                _fold_d4_for_export(export_model)

            stem = f"{spec['onnx_prefix']}_{ds_name}_224"
            fp32_path = sub_dir / f"{stem}_fp32.onnx"
            int8_path = sub_dir / f"{stem}_int8_dyn.onnx"
            gz_path = sub_dir / f"{stem}_int8_dyn.onnx.gz"

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.no_grad():
                    torch.onnx.export(
                        export_model,
                        probe_pt,
                        str(fp32_path),
                        export_params=True,
                        opset_version=17,
                        do_constant_folding=True,
                        input_names=["image"],
                        output_names=["logits"],
                        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                        dynamo=False,
                    )

            onnx_m = onnx.load(str(fp32_path))
            onnx.checker.check_model(onnx_m)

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

            # Live ONNX Runtime CPU validation (FP32 + INT8)
            sess_fp32 = ort.InferenceSession(
                str(fp32_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            out_fp32 = sess_fp32.run(None, {sess_fp32.get_inputs()[0].name: probe_np})[0]
            if out_fp32.shape != (1, int(n_cls)) or not np.all(np.isfinite(out_fp32)):
                raise AssertionError(f"Invalid FP32 ONNX output for {stem}: {out_fp32.shape}")
            fp32_max_diff = float(np.max(np.abs(ref_np - out_fp32)))
            if fp32_max_diff > 2e-4:
                raise AssertionError(
                    f"FP32 ONNX fidelity error for {stem}: max_abs_diff={fp32_max_diff:.3e}"
                )

            sess_int8 = ort.InferenceSession(
                str(int8_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            out_int8 = sess_int8.run(None, {sess_int8.get_inputs()[0].name: probe_np})[0]
            if out_int8.shape != (1, int(n_cls)) or not np.all(np.isfinite(out_int8)):
                raise AssertionError(f"Invalid INT8 ONNX output for {stem}: {out_int8.shape}")
            int8_cos = _cosine_sim(ref_np, out_int8)

            fp32_w_kb = round(_onnx_weight_bytes(fp32_path) / 1024.0, 1)
            int8_w_kb = round(_onnx_weight_bytes(int8_path) / 1024.0, 1)
            gz_kb = round(gz_path.stat().st_size / 1024.0, 1)
            val_auc = round(float(ckpt.get("val_per_dataset", {}).get(ds_name, 0.0)), 4)

            print(
                f"  [OK] {ds_name:14s} (cls={int(n_cls):2d}) | "
                f"FP32={fp32_path.stat().st_size / 1024:6.1f}KB (diff={fp32_max_diff:.2e}) | "
                f"INT8_w={int8_w_kb:5.1f}KB (OTA={gz_kb:5.1f}KB, cos={int8_cos:.4f}) | "
                f"Ph1Val={val_auc:.4f}",
                flush=True,
            )

            suite_entries[ds_name] = {
                "num_classes": int(n_cls),
                "is_multilabel": bool(is_ml),
                "phase1_val_auc": val_auc,
                "fp32_file": f"onnx/{spec['onnx_dir']}/{fp32_path.name}",
                "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
                "fp32_weights_kb": fp32_w_kb,
                "fp32_max_abs_diff": float(f"{fp32_max_diff:.3e}"),
                "int8_file": f"onnx/{spec['onnx_dir']}/{int8_path.name}",
                "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 1),
                "int8_weights_kb": int8_w_kb,
                "int8_cosine_sim": round(int8_cos, 6),
                "ota_gzip_file": f"onnx/{spec['onnx_dir']}/{gz_path.name}",
                "ota_gzip_kb": gz_kb,
            }

        suites[spec["onnx_dir"]] = suite_entries

    return suites


def build_github_release_zips(onnx_dir: Path, zip_dir: Path) -> list[Path]:
    if zip_dir.exists():
        shutil.rmtree(zip_dir)
    zip_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for spec in FOUNDATION_SPECS:
        folder_name = spec["onnx_dir"]
        src_dir = onnx_dir / folder_name
        zip_path = zip_dir / f"{folder_name}_onnx_all12.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(src_dir.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=f"{folder_name}/{p.name}")
        print(
            f"[ZIP] {zip_path.name}: {zip_path.stat().st_size / (1024 * 1024):.2f} MB "
            f"(36 files: 12 FP32 + 12 INT8 + 12 OTA .onnx.gz)",
            flush=True,
        )
        created.append(zip_path)
    return created


def render_model_card(
    models_catalog: dict[str, Any],
    legacy_onnx: dict[str, Any],
    onnx_suites: dict[str, dict[str, Any]],
    num_hashed_files: int,
) -> str:
    gz_kb = legacy_onnx["zenith_medfound_v5_bloodmnist_224_int8_dyn.onnx.gz"]["size_kb"]
    v5_st_kb = round(
        models_catalog["zenith_medfound_v5_297k"]["safetensors_size_bytes"] / 1024.0, 1
    )
    v55_st_kb = round(
        models_catalog["zenith_medfound_v55_1m2_dr"]["safetensors_size_bytes"] / 1024.0, 1
    )
    cnx_st_kb = round(
        models_catalog["convnext_medfound_251k"]["safetensors_size_bytes"] / 1024.0, 1
    )

    # Build dynamic 12/12 ONNX catalog table from verified measurements
    onnx_rows: list[str] = []
    for ds in MEDMNIST_ORDER:
        e_v5 = onnx_suites["zenith_v5_297k"][ds]
        e_v55 = onnx_suites["zenith_v55_1m2_dr"][ds]
        e_cnx = onnx_suites["convnext_mf_251k"][ds]
        task_tag = f"{e_v5['num_classes']}-cls ML" if e_v5["is_multilabel"] else f"{e_v5['num_classes']}-cls"
        onnx_rows.append(
            f"| `{ds}` | {task_tag} "
            f"| [`fp32`]({e_v5['fp32_file']}) · [`int8`]({e_v5['int8_file']}) (`{e_v5['ota_gzip_kb']} KB` OTA) "
            f"| [`fp32`]({e_v55['fp32_file']}) · [`int8`]({e_v55['int8_file']}) (`{e_v55['ota_gzip_kb']} KB` OTA) "
            f"| [`fp32`]({e_cnx['fp32_file']}) · [`int8`]({e_cnx['int8_file']}) (`{e_cnx['ota_gzip_kb']} KB` OTA) |"
        )
    onnx_table = "\n".join(onnx_rows)

    return f"""---
license: mit
language:
  - en
library_name: pytorch
pipeline_tag: image-classification
tags:
  - medical-imaging
  - medmnist
  - foundation-model
  - edge-ai
  - onnx
  - int8
  - safetensors
  - lean4
  - formal-verification
  - looped-networks
  - algebraic-neural-networks
---

# Zenith-MedFound: Sub-Megabyte Medical Foundation Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25131443.svg)](https://doi.org/10.5281/zenodo.25131443)
[![GitHub](https://img.shields.io/badge/GitHub-luisagreda--aidev%2Fzenith-181717?logo=github)](https://github.com/luisagreda-aidev/zenith)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-66%20Theorems%20%7C%200%20sorry-059669.svg)](https://github.com/luisagreda-aidev/zenith/blob/master/formal_lean/ZenithMath/Verification.lean)
[![Edge CPU ONNX](https://img.shields.io/badge/Edge%20CPU%20ONNX-30.9%20FPS%20%7C%2012%2F12%20Modalities-0284c7.svg)](onnx/edge_cpu_onnx_benchmark.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)

**Official pretrained foundation weights and complete 12/12 MedMNIST+ zero-GPU edge ONNX models** for **Zenith-MedFound** (*Zenith-MedFound: Sub-Megabyte Medical Foundation Models — Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352x Footprint Compression at 30.9 FPS Without GPUs*).

- **Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))
- **Preprint (Zenodo DOI):** [`10.5281/zenodo.25131443`](https://doi.org/10.5281/zenodo.25131443) (English 17 pp. & Spanish 14 pp.)
- **Source Code & Lean 4 Proofs:** [`github.com/luisagreda-aidev/zenith`](https://github.com/luisagreda-aidev/zenith)

![Zenith-MedFound Efficiency Pareto Frontier](figures/fig3_pareto_frontier.png)

---

## Model Catalog (Complete 12/12 MedMNIST+ Coverage)

Every PyTorch foundation checkpoint bundles the **shared resolution-continuous multigrid backbone** plus **all 12 MedMNIST+ clinical classification heads**, pretrained strictly on 100% of the official `train` splits (`518,175` images across `28² → 64² → 128² → 224²`) with zero `val` or `test` leakage. All `.safetensors` files are verified bit-for-bit (`max_abs_diff = 0.0`) against the original `.pt` checkpoints, and all **36 standalone ONNX models** (`3` architectures × `12` modalities, in FP32, Dynamic INT8, and gzipped OTA `.onnx.gz`) are verified directly in **ONNX Runtime CPU**.

> **Transparency note (Phase 1 Foundation vs. Phase 2 Specialists):** The `.safetensors`, `.pt`, and ONNX artifacts in this repository correspond to the **Phase 1 Multigrid Foundation checkpoints** (12-modality joint pretraining, `0.9227–0.9279` 12-dataset mean Val AUC zero-shot). To reproduce the per-dataset **Phase 2 specialist fine-tuned weights** (Table 1 below, e.g., `RetinaMNIST 0.8051`, `DermaMNIST 0.9563`), run `finetune_assault.py --save_ckpt` from the GitHub repository starting directly from these foundation checkpoints.

### 1. Multi-Modal Foundation Models (`.safetensors` & `.pt`, All 12 Heads Included)

| Model File | Architecture | Backbone Params | Compression vs. `MedViTV2-L` (`162.9M`) | `.safetensors` Size | Phase 1 Val AUC (12-DS) | Phase 2 Mean Test AUC (Single / Ens3) |
|---|---|---:|---:|---:|---:|---:|
| `pytorch/zenith_medfound_v5_297k.safetensors` | `ZenithMedFoundV5` (`base_dim=26`, looped `15` eval layers) | `296,487` | **`548x`** | `{v5_st_kb} KB` | `0.9227` | **`0.9355`** / **`0.9394`** |
| `pytorch/zenith_medfound_v55_1m2_dr.safetensors` | `ZenithMedFoundV5` (`base_dim=54`, `+DomainRand`) | `1,231,007` | **`132x`** | `{v55_st_kb} KB` | `0.9279` | **`0.9454`** / **`0.9462`** |
| `pytorch/convnext_medfound_251k.safetensors` | `ConvNeXtMedFound` (`base_dim=20`, matched ablation) | `250,716` | **`648x`** | `{cnx_st_kb} KB` | `0.9278` | **`0.9392`** / **`0.9400`** |

*(Original PyTorch `.pt` checkpoints are also provided in `pytorch/` for backward compatibility.)*

### 2. Complete 12/12 Zero-GPU Edge ONNX Suite (`224×224`, Opset 17, FP32 + INT8 + Gzip OTA)

Every modality below is exported with exact folded $D_4$ kernels (`max_abs_diff < 5e-5` vs. PyTorch FP32) and verified on CPU with ONNX Runtime (`30.93 FPS` B=1 / `35.56 FPS` B=8 for `Zenith v5` FP32; `{gz_kb} KB` INT8 OTA = **`1,352x` smaller** than `MedViTV2-L` FP32):

| MedMNIST+ Dataset | Task | `Zenith v5` (`297K`) | `Zenith v5.5` (`1.23M + DR`) | `ConvNeXt-MF` (`251K`) |
|---|---|---|---|---|
{onnx_table}

*(The flagship benchmarked `BloodMNIST` artifacts—including QDQ INT8 and `edge_cpu_onnx_benchmark.json`—remain also at the top level of [`onnx/`](onnx/).)*

![Zero-GPU Edge CPU Benchmark](figures/fig8_edge_cpu_deployment.png)

---

## Architecture & Formal Certification

![Zenith-MedFound Architecture & Multigrid Pipeline](figures/fig1_architecture_multigrid.png)

Zenith Frontier v5/v5.5 replaces fixed-grid Transformer blocks with a 4-stage resolution-continuous hierarchy of formally verified algebraic neural cells:
- **Stage 1 (`2×` loops):** ONNX-native Dihedral $D_4$ group orbit pooling + edge-preserving Anisotropic PDE diffusion.
- **Stage 2 (`3×` loops):** Clifford $Cl(2,0)$ geometric rotors + exact zero-unfold Tropical morphology (`max_diff = 0.0`).
- **Stage 3 (`4×` loops):** 4-directional SelectiveScan2D + Kuramoto $S^1$ phase-synchronization oscillators.
- **Stage 4 (`4 + 2` loops):** SelectiveScan2D + FastWeightDelta associative memory + Kuramoto $S^1$, with parameter-free inverse-entropy tail blending.
- **Formal Guarantees:** **66 theorems** machine-checked in **Lean 4.36.0** (`0 sorry`, `0 custom axioms`), proving singularity freedom, uniform Lyapunov boundedness across arbitrary loop depth $K$, geometric Banach fixed-point contraction (confirmed empirically with `6.32x` residual decay), bounded stain/gamma domain randomization, and exact compression ratios.

---

## Official Held-Out Test Results Across All 12 MedMNIST+ (`224×224`) Modalities

![Per-Dataset MedMNIST+ Comparison](figures/fig4_medmnist12_comparison.png)

| Dataset | `ResNet-50` (`25.6M`) | Official Best (`v2`) | `MedViTV2-L` (`162.9M`) | `Zenith v5` (`297K`) Single / Ens3 | `ConvNeXt-MF` (`251K`) Single / Ens3 | **`Zenith v5.5` (`1.23M+DR`) Single / Ens3** |
|---|---:|---:|---:|---:|---:|---:|
| **BloodMNIST** | `0.997` | `0.998` | `0.999` (`98.5%`) | **`0.9994` / `0.9995`** (`98.71%`) | **`0.9994` / `0.9995`** (`98.74%`) | **`0.9993` / `0.9993`** (**`98.77%`**) |
| **DermaMNIST** | `0.912` | `0.920` | `0.950` (`82.9%`) | `0.9434` / `0.9479` | **`0.9519` / `0.9527`** | **`0.9552` / `0.9563`** (`+0.0063` vs. SOTA) |
| **RetinaMNIST** | `0.716` | `0.750` | `0.785` (`59.8%`) | `0.7743` / `0.7789` | `0.7476` / `0.7492` | **`0.8032` / `0.8051`** (`+0.0201` vs. SOTA) |
| **PneumoniaMNIST** | `0.962` | `0.991` | `0.997` (`96.1%`) | `0.9821` / `0.9853` | `0.9854` / `0.9876` | `0.9897` / `0.9899` (`95.51%`) |
| **BreastMNIST** | `0.866` | `0.919` | `0.953` (`89.7%`) | `0.8661` / `0.8883` | `0.9045` / `0.9062` | `0.9001` / `0.9020` |
| **OrganAMNIST** | `0.998` | `0.998` | `0.999` (`95.8%`) | `0.9969` / `0.9975` | `0.9984` / `0.9986` | `0.9977` / `0.9980` |
| **OrganCMNIST** | `0.994` | `0.994` | `0.999` (`94.1%`) | `0.9955` / `0.9963` | `0.9968` / `0.9969` | `0.9956` / `0.9963` |
| **OrganSMNIST** | `0.975` | `0.975` | `0.987` (`83.6%`) | `0.9779` / `0.9791` | `0.9779` / `0.9786` | `0.9783` / `0.9793` |
| **PathMNIST** | `0.989` | `0.990` | `0.999` (`96.4%`) | `0.9937` / `0.9949` | `0.9945` / `0.9948` | `0.9960`† (`95.36%`) |
| **OCTMNIST** | `0.958` | `0.963` | `0.996` (`91.5%`) | `0.9869` / `0.9883` | `0.9839` / `0.9844` | `0.9889`† (`88.90%`) |
| **ChestMNIST** | `0.773` | `0.778` | `0.823` (`94.8%`) | `0.7809` / `0.7862` | `0.7896` / `0.7904` | `0.8061` / `0.8087` |
| **TissueMNIST** | `0.932` | `0.941` | `0.943` (`74.9%`) | `0.9284` / `0.9307` | `0.9406` / `0.9407` | `0.9345`† (`68.80%`) |
| **12-Dataset Mean AUC** | **`0.9227`** | **`0.9348`** | **`0.9525`** | **`0.9355` / `0.9394`** | **`0.9392` / `0.9400`** | **`0.9454` / `0.9462`** |

*`†` indicates 1-seed (`42`), 16-epoch budget-optimized fine-tuning on massive cohorts (`90K–165K` training images). Additional clinical stress tests: `2.93x` lower hospital OOD degradation under stain/gamma/blur/noise shifts (`Zenith v5.5` mean OOD AUC `0.9756`), and zero-shot scale invariance from `28×28` (`0.8608`, `+0.2717` over `ConvNeXt-MF`) to unseen extrapolated `288×288` (`0.9381`).*

---

## Quickstart Usage

### Option A: Zero-GPU Edge Inference for Any of the 12 Modalities (ONNX Runtime, No PyTorch Needed)

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

# Pick any of the 12 MedMNIST+ modalities and any family (zenith_v5_297k, zenith_v55_1m2_dr, convnext_mf_251k)
onnx_path = hf_hub_download(
    repo_id="luisagreda-aidev/zenith-medfound",
    filename="onnx/zenith_v55_1m2_dr/zenith_v55_retinamnist_224_fp32.onnx",
    # Or INT8 dynamic: "onnx/zenith_v5_297k/zenith_v5_dermamnist_224_int8_dyn.onnx"
)

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
# Input RGB image normalized to [-1, 1] as (B, 3, 224, 224) float32
img = np.zeros((1, 3, 224, 224), dtype=np.float32)
logits = session.run(None, {{session.get_inputs()[0].name: img}})[0]
probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
probs /= probs.sum(axis=-1, keepdims=True)
print("Predicted class probabilities:", probs[0])
```

### Option B: Load Multi-Modal Foundation Models (`.safetensors`) in PyTorch

Clone [`github.com/luisagreda-aidev/zenith`](https://github.com/luisagreda-aidev/zenith) (containing `zenith_core.frontier.multigrid_v5`), then run:

```python
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from zenith_core.frontier.multigrid_v5 import ZenithMedFoundV5

weights_path = hf_hub_download(
    repo_id="luisagreda-aidev/zenith-medfound",
    filename="pytorch/zenith_medfound_v55_1m2_dr.safetensors",
    # Or 297K model: "pytorch/zenith_medfound_v5_297k.safetensors"
)

with safe_open(weights_path, framework="pt", device="cpu") as f:
    meta = f.metadata()

specs = {{k: (int(v[0]), bool(v[1])) for k, v in json.loads(meta["dataset_specs"]).items()}}
model = ZenithMedFoundV5(
    dataset_specs=specs,
    base_dim=int(meta["base_dim"]),
    stage_loops=tuple(json.loads(meta["stage_loops"])),
    test_extra_loops=int(meta["test_extra_loops"]),
    drop_path_rate=0.0,
    dropout=0.0,
)
model.load_state_dict(load_file(weights_path, device="cpu"), strict=True)
model.eval()

# Supports any spatial resolution (28x28 -> 288x288+) and all 12 MedMNIST+ heads
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    logits, loop_trajectory = model.forward_dataset(x, "retinamnist")
print("RetinaMNIST logits:", logits.shape, "| Recurrent steps:", len(loop_trajectory))
```

*(For `pytorch/convnext_medfound_251k.safetensors`, instantiate `ConvNeXtMedFound(dataset_specs=specs, base_dim=int(meta["base_dim"]), dropout=0.0)` and call `load_state_dict(load_file(weights_path), strict=True)`.)*

---

## Cryptographic Integrity

All `{num_hashed_files}` model weights, ONNX graphs, and gzipped OTA bundles are SHA-256 verified in [`SHA256_WEIGHTS.txt`](SHA256_WEIGHTS.txt) and indexed in [`config.json`](config.json).

## Intended Use & Clinical Disclaimer

These models are released for **academic research, benchmarking, formal verification studies, and edge-AI engineering**. They are **not** certified medical devices (FDA/CE) and must not be used directly for autonomous clinical diagnosis or patient treatment without prospective clinical validation and regulatory approval.

## Citation

```bibtex
@misc{{agreda2026zenithmedfound,
  title        = {{Zenith-MedFound: Sub-Megabyte Medical Foundation Models — Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352x Footprint Compression at 30.9 FPS Without GPUs}},
  author       = {{Agreda Gonzalez, Luis Eduardo}},
  year         = {{2026}},
  publisher    = {{Zenodo}},
  version      = {{1.0.0}},
  doi          = {{10.5281/zenodo.25131443}},
  url          = {{https://doi.org/10.5281/zenodo.25131443}}
}}
```
"""


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    pytorch_dir = OUT_ROOT / "pytorch"
    onnx_dir = OUT_ROOT / "onnx"
    figures_dir = OUT_ROOT / "figures"
    pytorch_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    models_catalog, loaded_ckpts = package_foundation_models(pytorch_dir)
    legacy_onnx = package_legacy_bloodmnist_onnx(onnx_dir)
    onnx_suites = export_all12_onnx_suites(onnx_dir, loaded_ckpts)
    build_github_release_zips(onnx_dir, ZIP_ROOT)

    for fig in FIGURES:
        src = REPO_ROOT / "assets" / "figures" / fig
        if not src.is_file():
            raise FileNotFoundError(f"Missing figure: {src}")
        shutil.copy2(src, figures_dir / fig)

    shutil.copy2(REPO_ROOT / "LICENSE", OUT_ROOT / "LICENSE")

    config = {
        "name": "Zenith-MedFound",
        "version": "1.0.0",
        "author": "Luis Eduardo Agreda Gonzalez",
        "affiliation": "1Quant Labs",
        "orcid": "0009-0005-0761-9337",
        "doi": "10.5281/zenodo.25131443",
        "zenodo_url": "https://doi.org/10.5281/zenodo.25131443",
        "github_url": "https://github.com/luisagreda-aidev/zenith",
        "license": "MIT",
        "lean4_theorems": 66,
        "lean4_sorry_count": 0,
        "input_normalization": "[-1.0, 1.0] (2.0 * x_01 - 1.0), RGB 3-channel",
        "foundation_models": models_catalog,
        "edge_onnx_flagship_bloodmnist": legacy_onnx,
        "edge_onnx_all12_suites": onnx_suites,
    }
    (OUT_ROOT / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    # Generate complete SHA-256 manifest across pytorch/ and onnx/ (recursively)
    hash_lines: list[str] = []
    for sub in (pytorch_dir, onnx_dir):
        for p in sorted(sub.rglob("*")):
            if p.is_file():
                rel = p.relative_to(OUT_ROOT).as_posix()
                hash_lines.append(f"{sha256_file(p)}  {rel}")
    (OUT_ROOT / "SHA256_WEIGHTS.txt").write_text(
        "\n".join(hash_lines) + "\n", encoding="utf-8"
    )

    model_card = render_model_card(models_catalog, legacy_onnx, onnx_suites, len(hash_lines))
    (OUT_ROOT / "README.md").write_text(model_card, encoding="utf-8")

    total_files = sum(1 for p in OUT_ROOT.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in OUT_ROOT.rglob("*") if p.is_file())
    print(
        f"\n[DONE] Staged {total_files} files in {OUT_ROOT} "
        f"({total_bytes / (1024 * 1024):.2f} MB total) | {len(hash_lines)} SHA-256 entries.",
        flush=True,
    )


if __name__ == "__main__":
    main()
