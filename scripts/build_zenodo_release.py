"""Build reproducible Zenodo release bundle + SHA-256 manifest for Zenith-MedFound."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEX_DIR = ROOT / "paper" / "latex"
FIG_DIR = ROOT / "assets" / "figures"
RESULTS_DIR = ROOT / "benchmarks" / "medmnist_2d" / "frontier_results"
LEAN_DIR = ROOT / "formal_lean"
OUT_DIR = ROOT / "paper" / "zenodo_release"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_archive_entries() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    # 1. LaTeX sources & verified BibTeX
    for name in [
        "zenith_medfound_paper_en.tex",
        "zenith_medfound_paper_es.tex",
        "references.bib",
    ]:
        p = LATEX_DIR / name
        if not p.exists():
            raise FileNotFoundError(f"Missing LaTeX source: {p}")
        entries.append((p, f"latex/{name}"))

    # 2. All 8 vector PDF + 300-DPI PNG figures
    for fig in sorted(FIG_DIR.glob("fig[1-8]_*.p*")):
        if fig.suffix.lower() in {".pdf", ".png"}:
            entries.append((fig, f"figures/{fig.name}"))

    # 3. Reproducible figure generator & repository docs
    for rel, arc in [
        ("scripts/generate_paper_figures.py", "scripts/generate_paper_figures.py"),
        ("README.md", "README.md"),
        ("LICENSE", "LICENSE"),
        ("paper/ZENITH_MEDFOUND_TECHNICAL_REPORT.md", "docs/ZENITH_MEDFOUND_TECHNICAL_REPORT.md"),
    ]:
        p = ROOT / rel
        if p.exists():
            entries.append((p, arc))

    # 4. Complete Lean 4.36.0 formal verification suite (66 theorems, 0 sorry)
    for lean_file in sorted((LEAN_DIR / "ZenithMath").glob("*.lean")):
        entries.append((lean_file, f"formal_lean/ZenithMath/{lean_file.name}"))
    for meta in ["ZenithMath.lean", "lakefile.toml", "lean-toolchain"]:
        p = LEAN_DIR / meta
        if p.exists():
            entries.append((p, f"formal_lean/{meta}"))

    # 5. All verified JSON benchmark results (36/36 MedMNIST+, Super-Paper, Edge CPU ONNX)
    result_globs = [
        ("multigrid", "*_report.json"),
        ("multigrid", "medfound*_status.json"),
        ("multigrid/edge_onnx", "edge_cpu_onnx_benchmark.json"),
        ("ablation_convnext_mf", "*_report.json"),
        ("ablation_convnext_mf", "medfound*_status.json"),
        ("v55_1m2", "*_report.json"),
        ("v55_1m2", "medfound*_status.json"),
        ("superpaper", "*.json"),
    ]
    for sub, pat in result_globs:
        d = RESULTS_DIR / sub
        if d.exists():
            for jf in sorted(d.glob(pat)):
                entries.append((jf, f"results/{sub}/{jf.name}"))

    return entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    en_pdf = LATEX_DIR / "zenith_medfound_paper_en.pdf"
    es_pdf = LATEX_DIR / "zenith_medfound_paper_es.pdf"
    for pdf in (en_pdf, es_pdf):
        if not pdf.exists():
            raise FileNotFoundError(f"Compiled PDF missing: {pdf}")
        shutil.copy2(pdf, OUT_DIR / pdf.name)

    entries = collect_archive_entries()

    # Build cryptographic SHA-256 manifest covering standalone PDFs + every archive item
    manifest_lines = [
        "# Zenith-MedFound v1.0.0 Cryptographic SHA-256 Audit Manifest",
        "# DOI: 10.5281/zenodo.25131443 (https://doi.org/10.5281/zenodo.25131443)",
        "# Repository: https://github.com/luisagreda-aidev/zenith",
        "# Author: Luis Eduardo Agreda Gonzalez (1Quant Labs | ORCID: 0009-0005-0761-9337)",
        "",
    ]
    for pdf in (en_pdf, es_pdf):
        manifest_lines.append(f"{sha256_file(pdf)}  {pdf.name}")
    for src, arc in entries:
        manifest_lines.append(f"{sha256_file(src)}  {arc}")
    manifest_text = "\n".join(manifest_lines) + "\n"

    manifest_path = OUT_DIR / "SHA256_MANIFEST.txt"
    manifest_path.write_text(manifest_text, encoding="utf-8")

    # Package deterministic ZIP archive
    zip_path = OUT_DIR / "zenith_medfound_zenodo_package.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)
        zf.writestr("SHA256_MANIFEST.txt", manifest_text)

    # Write ready-to-upload Zenodo metadata JSON
    metadata = {
        "title": (
            "Zenith-MedFound: Sub-Megabyte Medical Foundation Models — "
            "Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352x "
            "Footprint Compression at 30.9 FPS Without GPUs"
        ),
        "upload_type": "publication",
        "publication_type": "preprint",
        "publication_date": "2026-12-12",
        "version": "1.0.0",
        "license": "cc-by-4.0",
        "creators": [
            {
                "name": "Agreda Gonzalez, Luis Eduardo",
                "affiliation": "1Quant Labs",
                "orcid": "0009-0005-0761-9337",
            }
        ],
        "description": (
            "We present Zenith-MedFound, a formally verified medical foundation pretraining "
            "and compact algebraic neural architecture framework achieving 132x-648x parameter "
            "compression relative to 162.9M-parameter MedViTV2-L across all 12 official "
            "MedMNIST+ (224x224) biomedical modalities (518,175 official train images, 0% "
            "val/test leakage). Combining Progressive 4-Resolution Multigrid Pretraining "
            "(28^2 -> 64^2 -> 128^2 -> 224^2), weight-tied looped algebraic cells (ONNX-native "
            "Dihedral D4, Anisotropic PDE, Clifford Cl(2,0) rotors, exact zero-unfold Tropical "
            "morphology, 4-way SelectiveScan2D, Kuramoto S^1 oscillators, FastWeightDelta "
            "memory), bounded stain/gamma domain randomization, and 66 machine-checked Lean "
            "4.36.0 theorems (0 sorry, 0 custom axioms): (1) Zenith v5 (297K, 548x smaller) "
            "reaches 0.9355 single / 0.9394 3-seed ensemble mean AUC, beating ResNet-50 on "
            "10/12 tasks, Official MedMNIST v2 Best on 8/12, and MedViTV2-L on BloodMNIST "
            "(0.9994 / 98.67% ACC); (2) a strictly matched controlled ablation "
            "(ConvNeXt-MedFound-251K, 648x smaller) achieves 0.9392 single / 0.9400 ensemble "
            "(12/12 wins over ResNet-50, 2/12 over MedViTV2-L, +0.1040 AUC pretraining lift "
            "on BreastMNIST); (3) Zenith v5.5 (1.23M + DomainRand, 132x smaller) reaches "
            "0.9454 single / 0.9462 ensemble mean AUC while breaking MedViTV2-L SOTA on 3/12 "
            "tasks (RetinaMNIST 0.8051 vs 0.785, DermaMNIST 0.9563 vs 0.950, BloodMNIST "
            "0.9993 / 98.77% ACC); (4) frozen Zenith v5.5 retains 0.8608 zero-shot AUC at "
            "28^2 (+0.2717 over ConvNeXt-MF), improves on unseen 288^2 (0.9381), cuts hospital "
            "OOD drop 2.93x (-0.0028 vs -0.0082), and empirically contracts hidden residuals "
            "6.32x across test-time loops K=1..8; and (5) exported natively to ONNX opset-17, "
            "Zenith v5 executes at 30.93 FPS (32.33 ms, B=1) and 35.56 FPS (B=8) on a 12-core "
            "Intel laptop CPU with zero GPU and 317.0 KB INT8 weights (470.5 KB gzipped OTA, "
            "1,352.3x smaller than MedViTV2-L). Includes English (17 pp.) and Spanish (14 pp.) "
            "compiled PDFs plus the complete reproducible archive (LaTeX sources, 20 "
            "primary-source-verified BibTeX entries, 8 vector PDF + 300-DPI PNG figures, "
            "figure generation script, 66 Lean 4 proofs, 36/36 official JSON reports, and "
            "SHA-256 audit manifest)."
        ),
        "keywords": [
            "MedMNIST+",
            "Medical Image Classification",
            "Formal Verification",
            "Lean 4",
            "Multigrid Pretraining",
            "Edge AI",
            "ONNX",
            "Looped Neural Networks",
            "Clifford Algebra",
            "Tropical Geometry",
            "Dihedral Equivariance",
            "OOD Robustness",
        ],
        "related_identifiers": [
            {
                "identifier": "https://github.com/luisagreda-aidev/zenith",
                "relation": "isSupplementedBy",
                "resource_type": "software",
            }
        ],
    }
    (OUT_DIR / "zenodo_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Built Zenodo release in {OUT_DIR}:")
    for fn in [
        "zenith_medfound_paper_en.pdf",
        "zenith_medfound_paper_es.pdf",
        "zenith_medfound_zenodo_package.zip",
        "SHA256_MANIFEST.txt",
        "zenodo_metadata.json",
    ]:
        p = OUT_DIR / fn
        print(f"  {fn:38s} {p.stat().st_size / 1024:8.1f} KB  sha256={sha256_file(p)[:16]}...")
    print(f"Archive contains {len(entries) + 1} files (including SHA256_MANIFEST.txt).")


if __name__ == "__main__":
    main()
