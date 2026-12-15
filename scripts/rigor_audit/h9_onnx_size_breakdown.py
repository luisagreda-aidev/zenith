"""H9b - Where do the bytes of the served ONNX files go, and how small can they honestly get?

Read-only on the published artifacts: it never rewrites anything under
`paper/hf_release/` or Hugging Face. Slimmed copies go to `--work_dir`.

For every model it reports
  1. a byte breakdown of the file: initializers (the weights), node protobufs
     (with the share taken by name strings and by `Constant` nodes) and
     `value_info` (shape annotations);
  2. the size after two LOSSLESS rewrites that change no arithmetic:
       a. drop `value_info` (ONNX Runtime re-infers shapes at load time),
       b. additionally rename every internal tensor/node to a short id;
  3. the maximum absolute output difference between the original and each
     slimmed file on REAL test images (never on random tensors).

Usage (CPU only):
  python scripts/rigor_audit/h9_onnx_size_breakdown.py \
      --data_npz ~/.medmnist/bloodmnist_224.npz --dataset bloodmnist \
      --out benchmarks/medmnist_2d/rigor_audit/h9b_onnx_size_breakdown.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnx
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]

FAMILIES = {
    "zenith_v5_297k": "zenith_v5_{ds}_224_{tag}.onnx",
    "zenith_v55_1m2_dr": "zenith_v55_{ds}_224_{tag}.onnx",
    "convnext_mf_251k": "convnext_mf_{ds}_224_{tag}.onnx",
}
TAGS = ("fp32", "int8_dyn")


def _size(msgs) -> int:
    return sum(m.ByteSize() for m in msgs)


def breakdown(model: onnx.ModelProto, file_bytes: int) -> Dict:
    g = model.graph
    for n in g.node:
        for a in n.attribute:
            if a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                raise SystemExit("subgraphs are not handled by this audit script")
    init_by_dtype: Counter = Counter()
    for t in g.initializer:
        init_by_dtype[onnx.TensorProto.DataType.Name(t.data_type)] += t.ByteSize()
    name_strings = sum(
        len(n.name) + sum(len(i) for i in n.input) + sum(len(o) for o in n.output) for n in g.node
    )
    ops = Counter(n.op_type for n in g.node)
    return {
        "file_kb": round(file_bytes / 1024, 1),
        "initializers_kb": round(_size(g.initializer) / 1024, 1),
        "initializers_by_dtype_kb": {
            k: round(v / 1024, 1) for k, v in sorted(init_by_dtype.items())
        },
        "nodes_kb": round(_size(g.node) / 1024, 1),
        "of_which_name_strings_kb": round(name_strings / 1024, 1),
        "of_which_constant_nodes_kb": round(
            _size([n for n in g.node if n.op_type == "Constant"]) / 1024, 1
        ),
        "value_info_kb": round(_size(g.value_info) / 1024, 1),
        "n_nodes": len(g.node),
        "n_value_info": len(g.value_info),
        "n_conv": ops.get("Conv", 0),
        "n_conv_integer": ops.get("ConvInteger", 0),
        "n_matmul_integer": ops.get("MatMulInteger", 0),
        "top_ops": ops.most_common(8),
    }


def strip_value_info(model: onnx.ModelProto) -> onnx.ModelProto:
    m = onnx.ModelProto()
    m.CopyFrom(model)
    del m.graph.value_info[:]
    return m


def rename_short(model: onnx.ModelProto) -> onnx.ModelProto:
    """Rename every internal tensor to a short id; graph inputs/outputs keep their names."""
    m = strip_value_info(model)
    g = m.graph
    keep = {i.name for i in g.input} | {o.name for o in g.output}
    mapping: Dict[str, str] = {}

    def short(name: str) -> str:
        if name == "" or name in keep:
            return name
        if name not in mapping:
            mapping[name] = f"t{len(mapping):x}"
        return mapping[name]

    for t in g.initializer:
        t.name = short(t.name)
    for n in g.node:
        n.name = ""
        n.doc_string = ""
        for i, v in enumerate(n.input):
            n.input[i] = short(v)
        for i, v in enumerate(n.output):
            n.output[i] = short(v)
    return m


def run(path: str, x: np.ndarray) -> np.ndarray:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    outs: List[np.ndarray] = []
    for s in range(0, len(x), 16):
        outs.append(sess.run(None, {name: x[s : s + 16]})[0])
    return np.concatenate(outs, axis=0)


def load_real_images(npz: str, n: int) -> np.ndarray:
    d = np.load(os.path.expanduser(npz))
    imgs = d["test_images"][:n]
    if imgs.ndim == 3:
        imgs = np.repeat(imgs[..., None], 3, axis=-1)
    # exact MedMNISTPlusDataset.fetch_batch transform: uint8 / 127.5 - 1.0, NCHW
    return (imgs.astype(np.float32) / 127.5 - 1.0).transpose(0, 3, 1, 2).copy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx_root", default=str(REPO / "paper" / "hf_release" / "onnx"))
    p.add_argument("--dataset", default="bloodmnist")
    p.add_argument(
        "--data_npz", required=True, help="MedMNIST+ 224 npz of the same dataset (real test images)"
    )
    p.add_argument("--n_images", type=int, default=64)
    p.add_argument(
        "--work_dir", required=True, help="where slimmed copies are written (outside the repo)"
    )
    p.add_argument("--out", required=True)
    a = p.parse_args()

    os.makedirs(a.work_dir, exist_ok=True)
    x = load_real_images(a.data_npz, a.n_images)
    results: Dict = {}
    for fam, pattern in FAMILIES.items():
        for tag in TAGS:
            src = Path(a.onnx_root) / fam / pattern.format(ds=a.dataset, tag=tag)
            if not src.exists():
                results[f"{fam}/{tag}"] = {"error": f"missing {src}"}
                continue
            model = onnx.load(str(src))
            entry = {"source": str(src.relative_to(REPO)).replace("\\", "/")}
            entry["breakdown"] = breakdown(model, src.stat().st_size)
            ref = run(str(src), x)
            for label, fn in (
                ("no_value_info", strip_value_info),
                ("no_value_info_short_names", rename_short),
            ):
                slim = fn(model)
                onnx.checker.check_model(slim)
                dst = Path(a.work_dir) / f"{fam}_{a.dataset}_{tag}_{label}.onnx"
                onnx.save(slim, str(dst))
                raw = dst.read_bytes()
                out = run(str(dst), x)
                entry[label] = {
                    "file_kb": round(len(raw) / 1024, 1),
                    "gzip_kb": round(len(gzip.compress(raw, compresslevel=9)) / 1024, 1),
                    "max_abs_diff_vs_original": float(np.max(np.abs(out - ref))),
                    "top1_agreement_pct": round(
                        float((out.argmax(1) == ref.argmax(1)).mean() * 100), 2
                    ),
                }
            entry["original_gzip_kb"] = round(
                len(gzip.compress(src.read_bytes(), compresslevel=9)) / 1024, 1
            )
            results[f"{fam}/{tag}"] = entry
            print(
                f"{fam:18s} {tag:8s} file={entry['breakdown']['file_kb']:8.1f} KB "
                f"(weights {entry['breakdown']['initializers_kb']:7.1f}) -> "
                f"lossless slim {entry['no_value_info_short_names']['file_kb']:7.1f} KB "
                f"(gzip {entry['no_value_info_short_names']['gzip_kb']:6.1f}) "
                f"max_diff={entry['no_value_info_short_names']['max_abs_diff_vs_original']:.1e}",
                flush=True,
            )

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = "unknown"
    report = {
        "hypothesis": "H9b_onnx_size_breakdown",
        "provenance": {
            "command": "scripts/rigor_audit/h9_onnx_size_breakdown.py",
            "git_commit": commit,
            "platform": platform.platform(),
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_images": f"first {len(x)} real test images of {a.dataset} (224x224)",
        },
        "results": results,
    }
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
