# Zenith-MedFound

### Sub-Megabyte Medical Foundation Models: Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352× Footprint Compression at 30.9 FPS Without GPUs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25131443.svg)](https://doi.org/10.5281/zenodo.25131443)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Zenith--MedFound-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/luisagreda-aidev/zenith-medfound)
[![GitHub Release](https://img.shields.io/badge/Release-v1.0.0-181717?logo=github)](https://github.com/luisagreda-aidev/zenith/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-66%20Theorems%20%7C%200%20sorry-059669.svg)](formal_lean/ZenithMath/Verification.lean)
[![MedMNIST+ 224x224](https://img.shields.io/badge/MedMNIST%2B%20224%C2%B2-12%2F12%20Official%20Test-7c3aed.svg)](paper/ZENITH_MEDFOUND_TECHNICAL_REPORT.md)
[![Edge CPU ONNX](https://img.shields.io/badge/Edge%20CPU%20ONNX-30.9%20FPS%20%7C%20317%20KB%20INT8-0284c7.svg)](benchmarks/medmnist_2d/frontier_results/multigrid/edge_onnx/edge_cpu_onnx_benchmark.json)
[![Python 3.11+](https://img.shields.io/badge/PyTorch-Triton%20%2B%20ONNX-1e293b.svg)](zenith_core/frontier/multigrid_v5.py)

**Official Preprint (Zenodo DOI [`10.5281/zenodo.25131443`](https://doi.org/10.5281/zenodo.25131443)):** [English Edition (17 pp.)](paper/latex/zenith_medfound_paper_en.pdf) | [Edición en Español (14 pp.)](paper/latex/zenith_medfound_paper_es.pdf) | [Markdown Technical Report](paper/ZENITH_MEDFOUND_TECHNICAL_REPORT.md)  
**Pretrained Weights & Edge ONNX:** [Hugging Face Model Hub (`luisagreda-aidev/zenith-medfound`)](https://huggingface.co/luisagreda-aidev/zenith-medfound) | [GitHub Release `v1.0.0`](https://github.com/luisagreda-aidev/zenith/releases/tag/v1.0.0)  
**Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela) · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337)

---

## Overview

**Zenith-MedFound** demonstrates that sub-megabyte neural architectures—**132× to 648× smaller** than `162.9M`-parameter medical Vision Transformers (`MedViTV2-L`)—can rival or surpass state-of-the-art clinical accuracy across all **12 MedMNIST+ (`224×224`) modalities**, run in real time on a standard laptop CPU without a GPU, and carry machine-checked mathematical guarantees in **Lean 4**.

The framework combines four tightly integrated engineering and research components:

1. **Progressive 4-Resolution Multigrid Foundation Pretraining (`MedFound`):** Jointly pretrains a single shared compact backbone across **100% of the official `train` splits of all 12 MedMNIST+ datasets (`518,175` clinical images)** through a `28² → 64² → 128² → 224²` curriculum with zero `val` or `test` leakage.
2. **Zenith Frontier v5 / v5.5 Looped Algebraic Cells:** A resolution-continuous 4-stage operator architecture combining Dihedral $D_4$ group equivariance, Anisotropic PDE diffusion, Clifford $Cl(2,0)$ geometric rotors, exact zero-unfold Tropical morphology (`max_diff = 0.00e+00`), SelectiveScan2D, Kuramoto $S^1$ phase oscillators, FastWeightDelta associative memory, weight-tied looped recurrent depth (`15` effective eval layers), and bounded stain/gamma domain randomization.
3. **Formal Mathematical Certification (Lean 4.36.0):** **66 machine-checked theorems** (`0 sorry`, `0 custom axioms`) certifying singularity freedom, Lyapunov trajectory boundedness across arbitrary loop depths $K$, geometric Banach fixed-point contraction, exact $D_4$ / $Cl(2,0)$ / symplectic invariants, bounded domain randomization, and exact compression bounds.
4. **Zero-GPU Edge Deployment (ONNX FP32 & INT8):** Native opset-17 ONNX export with `rot90`-free $D_4$ orbit folding delivering **`30.93 FPS` (`32.33 ms/img`)** at `224×224` on a 12-core Intel laptop CPU with **`317.0 KB`** INT8 weights (**`470.5 KB`** gzipped OTA bundle — **`1,352×` smaller** than `MedViTV2-L` FP32).

---

## System Architecture & Algebraic Operators

![Zenith-MedFound End-to-End Architecture & Multigrid Pipeline](assets/figures/fig1_architecture_multigrid.png)

![Zenith-MedFound Formally Verified Algebraic Neural Operators](assets/figures/fig2_algebraic_operators.png)

```mermaid
flowchart LR
    A["12 MedMNIST+ Modalities<br/>518,175 Official Train Images<br/>(0% Val/Test Leakage)"] --> B["Phase 1: Multigrid Pretraining<br/>Grid 28² → 64² → 128² → 224²<br/>Temp Sampling p_d ∝ N_d^0.40"]
    B --> C["Zenith Frontier v5 / v5.5 Backbone<br/>S1: D4 + Anisotropic PDE (2x)<br/>S2: Clifford Cl(2,0) + Zero-Unfold Tropical (3x)<br/>S3: SelectiveScan2D + Kuramoto S1 (4x)<br/>S4: Scan2D + FastWeightDelta + Kuramoto (4+2x)"]
    L["Lean 4 Formal Kernel<br/>66 Theorems · 0 sorry<br/>Lyapunov · Banach · D4 · Cl(2,0)"] -.-> C
    C --> D["Phase 2: 224×224 Specialist Polish<br/>Differential LR · Fused EMA · Model Soup<br/>Strict Val-Only TTA Selection"]
    D --> E["Official Held-Out Test Audit<br/>12/12 MedMNIST+ · OOD/ECE<br/>Few-Shot · MultiRes 28²→288²"]
    D --> F["Zero-GPU Edge Deployment<br/>ONNX FP32: 30.9 FPS (32.3 ms)<br/>ONNX INT8: 317 KB (470.5 KB OTA)"]
```

---

## Headline Results on MedMNIST+ (`224×224`, Official Held-Out Test)

![Zenith-MedFound Efficiency Pareto Frontier](assets/figures/fig3_pareto_frontier.png)

### 12-Dataset Aggregate Summary (Strict Anti-Leakage Protocol)

| Architecture | Parameters | Compression vs. `MedViTV2-L` | 12-Dataset Mean Single AUC | 12-Dataset Mean Ens3 AUC | Beats `ResNet-50 224²` (`0.9227`) | Beats Official Best (`0.9348`) | **Beats `MedViTV2-L` (`0.9525`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Zenith v5` (Multigrid)** | `297K` | **`548×`** | **`0.9355`** | **`0.9394`** | `10 / 12` | `8 / 12` | **`1 / 12`** (`Blood`) |
| **`ConvNeXt-MedFound` (Ablation)** | `251K` | **`648×`** | **`0.9392`** | **`0.9400`** | **`12 / 12`** | `8 / 12` | **`2 / 12`** (`Blood`, `Derma`) |
| **`Zenith v5.5` (+ DomainRand)** | **`1.23M`** | **`132×`** | **`0.9454`** | **`0.9462`** | **`11 / 12` (`12*` ens)** | **`8 / 12` (`9*` ens)** | **`3 / 12`** (`Retina`, `Derma`, `Blood`) |
| *Reference:* `ResNet-50 (224²)` | `25.56M` | `6.4×` | `0.9227` | — | — | — | — |
| *Reference:* `Official MedMNIST v2 Best` | *Best-of-All* | — | `0.9348` | — | — | — | — |
| *Reference:* `MedViTV2-L` (2025 SOTA) | `162.90M` | `1.0×` | `0.9525` | — | — | — | — |

*SOTA Records Broken vs. `162.9M`-parameter `MedViTV2-L`:*
- **`RetinaMNIST` (`Zenith v5.5`, `1.23M`, `132×` smaller):** **`0.8032 ± 0.0057`** Single / **`0.8051`** Ensemble vs. `MedViTV2-L 0.785` (**`+0.0201` AUC**).
- **`DermaMNIST` (`Zenith v5.5`, `1.23M`, `132×` smaller):** **`0.9552 ± 0.0005`** Single / **`0.9563`** Ensemble vs. `MedViTV2-L 0.950` (**`+0.0063` AUC**); `ConvNeXt-MedFound (251K, 648× smaller)` also surpasses SOTA at **`0.9519 / 0.9527`**.
- **`BloodMNIST` (`Zenith v5`, `297K`, `548×` smaller):** **`0.9994 ± 0.0000`** Single (`98.67%` ACC) / **`0.9995`** Ensemble (`98.71%` ACC) vs. `MedViTV2-L 0.999` (`98.5%` ACC); `Zenith v5.5` achieves **`0.9993` (`98.77%` ACC)**.

![Per-Dataset Official Test AUC Across All 12 MedMNIST+ Modalities](assets/figures/fig4_medmnist12_comparison.png)

### Controlled Ablation & Inductive-Bias Findings

![Controlled Peer-Review Ablation & 12-Dataset Inductive-Bias Map](assets/figures/fig5_ablation_inductive_bias.png)

Evaluating `ConvNeXt-MedFound (251K)` under the exact same 12-dataset MedFound Multigrid protocol cleanly separates pretraining gains from architectural bias:
- **Pretraining effect:** On `BreastMNIST`, MedFound pretraining lifts `ConvNeXt` by **`+0.1040` AUC** over from-scratch training (`0.8005 → 0.9045`) and enables a `251K` pure ConvNet to sweep `ResNet-50 224²` (`12/12`) and surpass `MedViTV2-L` on `BloodMNIST` and `DermaMNIST`.
- **Architectural bias at `<300K`:** `Zenith v5 (297K)` substantially outperforms `ConvNeXt-MedFound (251K)` on rotational vascular and layered retinal modalities (`RetinaMNIST +0.0297` ens, `OCTMNIST +0.0039` ens) and wins `7/7` low-data from-scratch tests (`+0.0921` at `Derma 1%`, `+0.1010` at `OCT 1%`), whereas `ConvNeXt-MedFound` leverages non-tied `7×7` kernels on broad-texture cohorts (`Breast`, `Tissue`, `Derma`). Expanding Zenith to `base_dim=54` (`1.23M`) with `DomainRand` resolves the narrow-channel bottleneck (`0.9454` single / `0.9462` ensemble, outperforming `ConvNeXt-MedFound` by `+0.0062` mean AUC).

---

## Clinical Reliability, Scale Continuity & Mechanistic Validation

![Clinical Low-Data Adaptation & Hospital OOD Robustness](assets/figures/fig6_clinical_fewshot_ood.png)

- **Low-Data Efficiency (`1% / 5% / 10%` Labels):** From scratch (zero pretraining), `Zenith v5 (297K)` outperforms `ConvNeXt-251K` across every modality and fraction tested (`Derma 1%`: `0.7367` vs. `0.6446`; `OCT 1%`: `0.9487` vs. `0.8477`). With MedFound initialization, `Zenith v5` achieves **`0.9181`** on `DermaMNIST` (`71` images), **`0.9926`** on `PathMNIST` (`901` images), and **`0.9780`** on `OCTMNIST` (`975` images).
- **Hospital Scanner/Stain OOD Robustness & Calibration:** Across 6 modalities under deterministic Gamma (`1.45`), Stain Matrix, Optical Blur (`5×5`), and Sensor Noise (`σ=0.08`) corruptions, `Zenith v5.5 + DomainRand` cuts mean OOD drop **`2.93×`** (`-0.0028` vs. `-0.0082` for `v5 No-DR` and `-0.0058` for `ConvNeXt-MF No-DR`), reaching **`0.9756`** mean OOD AUC (`+0.0119` over `ConvNeXt-MF` under stain shift).

![Zero-Shot Scale Invariance & Empirical Banach Contraction](assets/figures/fig7_multires_banach_ttc.png)

- **Zero-Shot Multigrid Scale Invariance (`28² → 288²`, Zero Retraining):** Frozen `ConvNeXt-MedFound` collapses on coarse grids (`28²: 0.5891`, `64²: 0.6990`, `288²: 0.9309`). Frozen `Zenith v5.5` preserves accuracy across a `10×` resolution span (**`28²: 0.8608`**, **`+0.2717`** over ConvNeXt; **`64²: 0.8781`**; **`224²: 0.9380`**; unseen extrapolated **`288²: 0.9381`**).
- **Empirical Verification of Lean 4 Banach Contraction:** Varying Stage-4 recurrent depth $K = 1 \dots 8$ at inference time (zero retraining) contracts normalized hidden-state residuals $\delta_k = \|f_k - f_{k-1}\|_2 / \|f_1\|_2$ by **`6.32×`** (`0.1233 → 0.0195`) with stable AUC (`0.9379 ± 0.0002`).
- **Cross-Family Hybrid Ensembles (`548K`, `297× < MedViTV2-L`):** Combining one `Zenith v5 (297K)` and one `ConvNeXt-MF (251K)` improves 12-dataset zero-shot AUC (`0.9139` vs. `0.9077`/`0.9104`) and beats both specialist parents on `BreastMNIST` (`0.9194`, surpassing `OffBest 0.919`), `RetinaMNIST` (`0.7716`), and `PneumoniaMNIST` (`0.9847`).

---

## Zero-GPU Real-Time Edge Deployment

![Zero-GPU Intel CPU Benchmark & Deployment Footprint](assets/figures/fig8_edge_cpu_deployment.png)

Measured on a standard Intel 12-logical-core Windows 11 laptop CPU (`ZERO GPU`) at full `224×224` diagnostic resolution (`Zenith v5`, `297,327` params, 15 effective eval layers):

| Format / Runtime | Weight Size | Compressed OTA | Fidelity vs. PyTorch FP32 | Latency (B=1) | Throughput (B=1 / B=8) |
|---|---:|---:|---|---:|---:|
| PyTorch FP32 (CPU) | `1,161.4 KB` | — | Reference | `79.87 ms` | `12.52 / 24.48 FPS` |
| **ONNX Runtime FP32** | `1,152.9 KB` | `~920 KB` | `max_diff 1.29e-5` · `100%` Top-1 | **`32.33 ms`** | **`30.93 / 35.56 FPS`** |
| **ONNX Runtime INT8** | **`317.0 KB`** | **`470.5 KB`** (`1,352× < SOTA`) | `cos 0.9977` · `93.75%` Top-1 | `45.38 ms` | `22.04 / 23.16 FPS` |

---

## Pretrained Models & Edge ONNX Downloads

Binary weights are kept out of git history and hosted natively on the **[Hugging Face Model Hub](https://huggingface.co/luisagreda-aidev/zenith-medfound)** (with SHA-256 verification and bit-exact `.safetensors` conversion, `max_diff = 0.0`) as well as mirrored in **[GitHub Release `v1.0.0`](https://github.com/luisagreda-aidev/zenith/releases/tag/v1.0.0)**:

| Model / Artifact | Params / Format | Size | 12-DS Mean Test AUC | Download |
|---|---|---:|---:|---|
| **`Zenith-MedFound v5`** (`base_dim=26`, 12 heads) | `296K` backbone (`.safetensors` + `.pt`) | `1,217.2 KB` | `0.9355` / `0.9394` ens | [Hugging Face](https://huggingface.co/luisagreda-aidev/zenith-medfound/tree/main/pytorch) |
| **`Zenith-MedFound v5.5 + DR`** (`base_dim=54`, 12 heads) | `1.23M` backbone (`.safetensors` + `.pt`) | `4,908.3 KB` | **`0.9454`** / **`0.9462`** ens | [Hugging Face](https://huggingface.co/luisagreda-aidev/zenith-medfound/tree/main/pytorch) |
| **`ConvNeXt-MedFound`** (`base_dim=20`, 12 heads ablation) | `251K` backbone (`.safetensors` + `.pt`) | `1,020.6 KB` | `0.9392` / `0.9400` ens | [Hugging Face](https://huggingface.co/luisagreda-aidev/zenith-medfound/tree/main/pytorch) |
| **`All 12/12 MedMNIST+ ONNX Suites (36 Models)`** | ONNX opset-17 FP32 + INT8 + `.onnx.gz` (`v5`, `v5.5`, `ConvNeXt-MF`) | `244–1,254 KB` OTA | All 12 Modalities Verified | [GitHub Release `v1.0.0`](https://github.com/luisagreda-aidev/zenith/releases/tag/v1.0.0) · [HF ONNX](https://huggingface.co/luisagreda-aidev/zenith-medfound/tree/main/onnx) |

```python
import numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download

# Zero-GPU 224x224 real-time clinical inference (30.93 FPS on Intel laptop CPU)
onnx_path = hf_hub_download(
    repo_id="luisagreda-aidev/zenith-medfound",
    filename="onnx/zenith_medfound_v5_bloodmnist_224_fp32.onnx",
)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
logits = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 224, 224), dtype=np.float32)})[0]
```

---

## Formal Verification in Lean 4 (66 Theorems, 0 `sorry`)

All mathematical operator invariants are verified directly inside Lean 4 (`formal_lean/ZenithMath/`):

| Module | Certified Invariants |
|---|---|
| `OrderedField.lean` / `RatModel.lean` | Constructive rational model proving consistency of the algebraic foundation. |
| `Activations.lean` / `OmniAndKAN.lean` | Singularity-free safe division, Lipschitz `< 1` Charbonnier, B-spline partition of unity. |
| `MetaArchitecture.lean` | Bounded liquid ODE trajectories, monotone capsule squashing, valid group normalization. |
| `FrontierPrimitives.lean` | Well-posed Padé rationals, anisotropic PDE discrete max principle, unitary complex wave norm, bounded Chebyshev $T_0\text{--}T_4$, contractive FastWeightDelta, acyclic DAGs. |
| `FrontierV4.lean` | Exact $Cl(2,0)$ rotor isometry, $S^1$ Kuramoto tangent orthogonality, symplectic Verlet ($\det = 1$), exact $D_4$ dihedral presentation, 1-Lipschitz Tropical morphology. |
| `FrontierV5Looped.lean` | Uniform Lyapunov bound for all recurrent depths $K \in \mathbb{N}$, geometric Banach contraction, convex Deep Supervision bound. |
| `FrontierV5Multigrid.lean` | 4-stage multigrid energy bound, bounded stain/contrast affine & convex domain randomization, exact compression bounds (`≥546×` v5, `≥130×` v5.5 vs. `162.9M`). |

---

## Repository Structure

```text
zenith/
├── assets/figures/                         # 8 reproducible vector PDF + 300-DPI PNG figures
├── paper/
│   ├── latex/                              # Bilingual LaTeX sources, verified BibTeX & compiled PDFs (EN + ES)
│   └── ZENITH_MEDFOUND_TECHNICAL_REPORT.md # Complete Markdown technical report
├── formal_lean/                            # Lean 4.36.0 proof suite (66 theorems, 0 sorry)
│   └── ZenithMath/                         # OrderedField, FrontierV4, FrontierV5Looped, FrontierV5Multigrid, Verification
├── zenith_core/
│   └── frontier/
│       ├── primitives.py                   # Zero-unfold Tropical, ONNX-native D4, Clifford, Kuramoto, Scan2D, FastWeight
│       ├── looped_v5.py                    # LoopedFrontierStage + Banach contraction + Deep Supervision
│       ├── multigrid_v5.py                 # ZenithMultigridV5Backbone, ZenithMedFoundV5, ConvNeXtMedFound
│       └── recursive_lm.py                 # Cross-domain Zenith v5 RecursiveLM + CausalFastWeightDelta1DOp
├── benchmarks/
│   ├── medmnist_2d/
│   │   ├── frontier_multigrid/             # Phase 1 pretrain, Phase 2 assault, Super-Paper suite, ONNX/INT8 export
│   │   ├── frontier_rtx6000/               # Dual-GPU SSE live streaming dashboard (v5, v5.5, ConvNeXt-MF)
│   │   └── frontier_results/               # Verified JSON reports (36/36 MedMNIST+, Super-Paper, Edge CPU ONNX)
│   └── edge_reasoning_lm/                  # Cross-domain symbolic reasoning benchmark (GroupS4 & VarChain)
├── scripts/
│   ├── generate_paper_figures.py           # Reproducible 300-DPI figure generator from JSON artifacts
│   └── build_hf_release.py                 # Safetensors/ONNX packaging & bit-exact verification suite
└── tests/                                  # Pytest suites covering multigrid, looped v5, and RecursiveLM
```

---

## Quickstart & Reproduction

```bash
# 1. Verify all 66 Lean 4 theorems (0 sorry, 0 custom axioms)
cd formal_lean && lake build && cd ..

# 2. Run unit tests and linter
pytest tests/test_frontier_v5_multigrid.py tests/test_frontier_v5_looped.py tests/test_frontier_v5_recursive_lm.py
ruff check zenith_core benchmarks orchestrator tests examples scripts

# 3. Export Zenith-MedFound v5 to ONNX FP32 + INT8 and benchmark local CPU (zero GPU)
python benchmarks/medmnist_2d/frontier_multigrid/export_edge_onnx.py

# 4. Run Phase 1 Multigrid Pretraining (Zenith v5 <298K, ConvNeXt-MF 251K, or Zenith v5.5 ~1.23M + DomainRand)
python benchmarks/medmnist_2d/frontier_multigrid/pretrain_medfound.py \
  --arch zenith --max_params 1250000 --domain_rand --compile \
  --data_root /path/to/medmnist_224 --output_dir benchmarks/medmnist_2d/frontier_results/v55_1m2

# 5. Run Phase 2 224x224 Specialist Assault (3 seeds, strict val-only TTA & Model Soup)
python benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py \
  --arch zenith --max_params 1250000 --domain_rand --compile \
  --dataset retinamnist --data_root /path/to/medmnist_224 --seeds 42 43 44

# 6. Run Super-Paper Suite (Few-Shot, OOD/ECE, Zero-Shot MultiRes + Banach TTC, Hybrid 548K)
python benchmarks/medmnist_2d/frontier_multigrid/superpaper_suite.py --tasks all

# 7. Regenerate all 8 publication figures (vector PDF + 300-DPI PNG) from verified JSON artifacts
python scripts/generate_paper_figures.py
```

---

## Citation

```bibtex
@misc{agreda2026zenithmedfound,
  title        = {Zenith-MedFound: Sub-Megabyte Medical Foundation Models — Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352x Footprint Compression at 30.9 FPS Without GPUs},
  author       = {Agreda Gonzalez, Luis Eduardo},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25131443},
  url          = {https://doi.org/10.5281/zenodo.25131443}
}
```

## License

Released under the [MIT License](LICENSE).
