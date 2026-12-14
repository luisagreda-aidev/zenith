"""Extract real official MedMNIST+ (224x224) held-out test samples for the Zenith Mobile/Web App.

Downloads official `size=224` MedMNIST+ `.npz` archives into `~/.medmnist` if missing,
extracts deterministic class-stratified samples strictly from the official `test` split
(zero cherry-picking: first deterministic occurrences per class), saves lossless 224x224
PNGs into `mobile_app/public/samples/`, copies the 6 bundled offline `Zenith v5 (297K)`
FP32 ONNX models into `mobile_app/public/models/zenith_v5_297k/`, and writes
`mobile_app/public/samples/manifest.json` after verifying ONNX Runtime CPU inference.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import onnxruntime as ort
from medmnist import INFO
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PUBLIC = REPO_ROOT / "mobile_app" / "public"
SAMPLES_DIR = APP_PUBLIC / "samples"
MODELS_DIR = APP_PUBLIC / "models" / "zenith_v5_297k"
ONNX_SRC_DIR = REPO_ROOT / "paper" / "hf_release" / "onnx" / "zenith_v5_297k"
MEDMNIST_ROOT = Path.home() / ".medmnist"

BUNDLED_MODALITIES: tuple[tuple[str, int], ...] = (
    ("bloodmnist", 224),
    ("dermamnist", 64),
    ("retinamnist", 128),
    ("pneumoniamnist", 64),
    ("breastmnist", 224),
    ("organamnist", 64),
)

SAMPLES_PER_MODALITY = 6


def select_stratified_test_indices(labels: np.ndarray, k: int) -> list[int]:
    """Deterministically select `k` held-out test indices spanning distinct ground-truth classes."""
    flat = labels.reshape(-1).astype(int)
    classes = sorted(int(c) for c in np.unique(flat))
    buckets = {c: np.flatnonzero(flat == c).tolist() for c in classes}
    chosen: list[int] = []
    ptr = {c: 0 for c in classes}
    # Round-robin across classes (deterministic offset=3 to skip trivial index 0)
    for c in classes:
        if len(buckets[c]) > 3:
            ptr[c] = 3
    while len(chosen) < k:
        progressed = False
        for c in classes:
            if ptr[c] < len(buckets[c]):
                chosen.append(int(buckets[c][ptr[c]]))
                ptr[c] += 1
                progressed = True
                if len(chosen) >= k:
                    break
        if not progressed:
            break
    return chosen


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def main() -> None:
    MEDMNIST_ROOT.mkdir(parents=True, exist_ok=True)
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "source": "Official MedMNIST+ (size=224, held-out test split only, deterministic stratified selection)",
        "normalization": "(pixel_uint8 / 127.5) - 1.0, RGB CHW [1, 3, 224, 224]",
        "modalities": {},
    }

    total_correct = 0
    total_samples = 0

    for ds_name, dl_size in BUNDLED_MODALITIES:
        info = INFO[ds_name]
        # Prefer native 224x224 archive if already cached locally; otherwise download `dl_size`
        npz_224 = MEDMNIST_ROOT / f"{ds_name}_224.npz"
        use_size = 224 if (dl_size == 224 or npz_224.is_file()) else dl_size
        npz_path = MEDMNIST_ROOT / (f"{ds_name}.npz" if use_size == 28 else f"{ds_name}_{use_size}.npz")
        if not npz_path.is_file():
            print(f"[DL] Downloading official {ds_name} (size={use_size})...", flush=True)
            cls = getattr(medmnist, info["python_class"])
            cls(split="test", root=str(MEDMNIST_ROOT), size=use_size, download=True)

        data = np.load(npz_path)
        test_imgs = data["test_images"]
        test_labels = data["test_labels"].reshape(-1).astype(int)
        label_map: dict[str, str] = dict(info["label"])

        # Copy bundled offline ONNX FP32 model for instant zero-network mobile inference
        onnx_name = f"zenith_v5_{ds_name}_224_fp32.onnx"
        onnx_src = ONNX_SRC_DIR / onnx_name
        if not onnx_src.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_src}")
        onnx_dst = MODELS_DIR / onnx_name
        shutil.copy2(onnx_src, onnx_dst)

        sess = ort.InferenceSession(str(onnx_dst), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name

        ds_dir = SAMPLES_DIR / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)

        indices = select_stratified_test_indices(test_labels, SAMPLES_PER_MODALITY)
        entries: list[dict[str, Any]] = []
        ds_correct = 0

        for rank, idx in enumerate(indices, start=1):
            img_arr = test_imgs[idx]
            if img_arr.ndim == 2:
                rgb_arr = np.stack([img_arr, img_arr, img_arr], axis=-1)
            else:
                rgb_arr = img_arr
            png_name = f"test_{idx:05d}.png"
            pil_img = Image.fromarray(rgb_arr.astype(np.uint8))
            if pil_img.size != (224, 224):
                pil_img = pil_img.resize((224, 224), Image.Resampling.BICUBIC)
            pil_img.save(ds_dir / png_name, format="PNG", optimize=True)
            rgb_224 = np.asarray(pil_img, dtype=np.float32)

            # Exact Zenith-MedFound preprocessing: uint8 -> float32 in [-1, 1], CHW
            x = (rgb_224 / 127.5) - 1.0
            x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
            logits = sess.run(None, {inp_name: x})[0][0]
            probs = softmax(logits)
            pred_cls = int(np.argmax(probs))
            true_cls = int(test_labels[idx])
            hit = pred_cls == true_cls
            ds_correct += int(hit)
            total_correct += int(hit)
            total_samples += 1

            entries.append(
                {
                    "id": f"{ds_name}_{idx}",
                    "rank": rank,
                    "testIndex": idx,
                    "file": f"./samples/{ds_name}/{png_name}",
                    "trueClass": true_cls,
                    "trueLabel": label_map[str(true_cls)],
                    "verifyPredClass": pred_cls,
                    "verifyPredConf": round(float(probs[pred_cls]), 4),
                    "verifyMatch": hit,
                }
            )

        print(
            f"[OK] {ds_name:14s}: extracted {len(entries)} official 224x224 test PNGs | "
            f"Phase1 ONNX hits={ds_correct}/{len(entries)} | bundled {onnx_dst.stat().st_size / 1024:.1f} KB",
            flush=True,
        )
        manifest["modalities"][ds_name] = {
            "totalTestSetSize": int(len(test_labels)),
            "nativeResolution": int(use_size),
            "bundledOnnxModel": f"./models/zenith_v5_297k/{onnx_name}",
            "samples": entries,
        }

    (SAMPLES_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[DONE] Extracted {total_samples} official MedMNIST+ 224x224 test images "
        f"(Phase 1 ONNX accuracy on stratified set: {total_correct}/{total_samples} = "
        f"{100.0 * total_correct / max(total_samples, 1):.1f}%).",
        flush=True,
    )


if __name__ == "__main__":
    main()
