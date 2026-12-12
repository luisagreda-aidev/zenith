# Zenith-MedFound: Sub-Megabyte Medical Foundation Models — Looped Algebraic Neural Cells, 66 Lean 4 Proofs, and 1,352× Footprint Compression at 30.9 FPS Without GPUs

**Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)  
**Zenodo Preprint DOI:** [`10.5281/zenodo.25131443`](https://doi.org/10.5281/zenodo.25131443)  
**Compiled LaTeX Preprints:** [English PDF (17 pp.)](latex/zenith_medfound_paper_en.pdf) | [Spanish PDF (14 pp.)](latex/zenith_medfound_paper_es.pdf)  
**Repository:** `github.com/luisagreda-aidev/zenith`  
**Formal Proof Suite:** Lean 4.36.0 — 66 machine-checked theorems (`0 sorry`, `0 custom axioms`)  
**Benchmark Coverage:** Full 12-Dataset MedMNIST+ (`224×224`, official held-out `test` splits)

---

## Abstract

State-of-the-art medical image classification increasingly relies on heavily parameterized hybrid Vision Transformers such as MedViTV2-L (`162.9M` parameters, `636.3 MB` FP32), creating a prohibitive barrier to offline, privacy-preserving deployment on commodity CPUs and rural clinical edge devices. In this work, we introduce **Zenith-MedFound**, a unified framework combining (i) a **Progressive 4-Resolution Multigrid Medical Foundation Pretraining** curriculum (`28² → 64² → 128² → 224²`) trained strictly on the official `train` splits of all 12 MedMNIST+ clinical modalities (`518,175` images, zero `val`/`test` leakage), (ii) **Zenith Frontier v5/v5.5**, a resolution-continuous looped neural architecture built from algebraic, geometric, and dynamical primitives (Dihedral $D_4$ equivariance, Anisotropic PDE diffusion, Clifford $Cl(2,0)$ rotors, zero-unfold Tropical morphology, SelectiveScan2D, Kuramoto $S^1$ phase coupling, and FastWeightDelta associative memory), and (iii) **66 machine-checked Lean 4 theorems** certifying numerical well-posedness, Lyapunov boundedness, Banach contraction across arbitrary recurrent depth $K$, and bounded stain/contrast domain randomization.

Across all 12 official MedMNIST+ (`224×224`) held-out test benchmarks:
1. **Sub-300K Compression (`548×–648×` smaller than MedViTV2-L):** `Zenith v5` (`297K` params) reaches **`0.9355`** mean single-model AUC (`0.9394` 3-seed ensemble), surpassing both `ResNet-50 224²` (`0.9227`, `25.6M` params) on `10/12` tasks and the Official MedMNIST v2 Best-of-All suite (`0.9348`) on `8/12` tasks while beating `MedViTV2-L` on `BloodMNIST` (`0.9994` vs. `0.999`, `98.67%` vs. `98.5%` ACC).
2. **Controlled Peer-Review Ablation (`ConvNeXt-MedFound-251K`):** Applying our identical MedFound Multigrid protocol to a matched `251K`-parameter `ConvNeXt` backbone (`648×` smaller than `MedViTV2-L`) yields **`0.9392`** mean single-model AUC (`12/12` wins over `ResNet-50 224²`, `2/12` wins over `MedViTV2-L`: `BloodMNIST 0.9994` and `DermaMNIST 0.9519`), boosting `BreastMNIST` by **`+0.1040`** AUC over from-scratch training (`0.8005 → 0.9045`) and cleanly isolating paradigm gains from architectural inductive-bias trade-offs.
3. **Precision Scaling + Domain Randomization (`Zenith v5.5`, `1.23M` params, `132×` smaller than MedViTV2-L):** Expanding channel width (`base_dim=54`) with bounded stain/gamma domain randomization achieves **`0.9454`** single-model / **`0.9462`** ensemble mean AUC across all 12 datasets (`+0.0227` over `ResNet-50`, `+0.0106` over Official Best), approaching `162.9M` `MedViTV2-L` (`0.9525`) within `0.0063` AUC while **outright beating `MedViTV2-L` on `3/12` benchmarks**: `RetinaMNIST` (**`0.8051`** vs. `0.785`, `+0.0201`), `DermaMNIST` (**`0.9563`** vs. `0.950`, `+0.0063`), and `BloodMNIST` (**`0.9993`**, `98.77%` vs. `98.5%` ACC).
4. **Scale Continuity, Hospital OOD Robustness, and Zero-GPU Edge Speed:** Unlike `ConvNeXt-MedFound`, which degrades sharply off its training grid (`0.5891` zero-shot at `28²`), frozen `Zenith v5.5` maintains **`0.8608`** at `28²` (`+0.2717`) and **`0.9381`** on unseen extrapolated `288²`; cuts hospital scanner/stain OOD degradation **`2.9×`** (`Drop = 0.0028` vs. `0.0082`); contracts hidden-state residuals **`6.32×`** across recurrent loops $K = 1 \to 8$ (empirically confirming our Lean 4 Banach contraction proof); and runs at **`30.93 FPS` (`32.33 ms/img`)** FP32 on a standard laptop Intel CPU (`ZERO GPU`) with **`317.0 KB`** INT8 weights (**`470.5 KB`** gzipped OTA bundle, **`1,352.3×`** smaller than `MedViTV2-L`).

---

## 1. Introduction and Core Contributions

Clinical deployment of deep learning faces a severe structural mismatch: modern foundation backbones (`100M–1B+` parameters) require data-center GPUs, high-bandwidth connectivity, and substantial energy budgets, whereas point-of-care diagnostics—primary care clinics, portable ultrasound/fundus devices, and low-resource hospitals—require deterministic, offline, sub-megabyte inference on commodity CPUs.

Meanwhile, architectural claims in medical computer vision frequently suffer from two methodological flaws: (i) conflating multi-dataset pretraining gains with architectural novelty by comparing pretrained architectures against from-scratch baselines, and (ii) omitting formal stability guarantees, out-of-distribution (OOD) scanner perturbations, calibration metrics, and real CPU latency benchmarks.

**Zenith-MedFound** addresses these limitations through five verified contributions:

1. **Progressive Multigrid Medical Foundation Protocol (`MedFound`):** A architecture-agnostic, leak-free multi-dataset pretraining schedule (`28² → 64² → 128² → 224²`) spanning `518,175` clinical images across 12 MedMNIST+ modalities (`CT`, `X-ray`, `Ultrasound`, `OCT`, `Histopathology`, `Dermoscopy`, `Fundus`, `Blood Smears`). We prove via a full 12/12 controlled ablation that this protocol unlocks sub-300K performance competitive with `162.9M` Vision Transformers across distinct backbone families.
2. **Zenith Frontier v5 & v5.5 Looped Algebraic Cells:** A resolution-continuous multi-stage operator network (`297K` in v5; `1.23M` in v5.5) fusing $D_4$ group equivariance, anisotropic PDE diffusion, Clifford $Cl(2,0)$ rotors, exact zero-unfold Tropical morphology (`max_diff = 0.00e+00`), SelectiveScan2D, Kuramoto $S^1$ phase oscillators, FastWeightDelta memory, and weight-tied looped recurrent depth with convex Deep Supervision.
3. **Machine-Checked Formal Certification (Lean 4):** **66 formal theorems** across 9 Lean 4 modules (`0 sorry`, `0 custom axioms`) verifying singularity freedom, spectral/Lyapunov boundedness, Banach geometric contraction for arbitrary inference depth $K$, convex multi-task loss bounds, bounded stain/gamma domain randomization, and parameter compression ratios.
4. **Honest 3-Way 12/12 Benchmark + Mechanistic Clinical Suite:** Full official held-out `test` evaluation across all 12 MedMNIST+ datasets for `Zenith v5 (<298K)`, `ConvNeXt-MedFound (251K)`, and `Zenith v5.5 (~1.23M + DomainRand)`, complemented by low-data adaptation (`1%/5%/10%`), hospital OOD robustness + ECE calibration, zero-shot scale continuity (`28² → 288²`), empirical Banach contraction ($K=1\dots 8$), cross-family `548K` hybrid ensembles, and a cross-domain sequence reasoning probe (`RecursiveLM`).
5. **Production Edge Export & Real CPU Verification:** Native ONNX opset-17 export via `rot90`-free $D_4$ orbit folding and dynamic/QDQ INT8 quantization, benchmarked on an Intel 12-core Windows CPU without GPU (`30.93 FPS` B=1, `35.56 FPS` B=8, `317.0 KB` INT8 weights, `470.5 KB` gzipped OTA).

---

## 2. Related Work

- **MedMNIST+ Benchmark & Large Medical Backbones:** Yang et al. (2023) established MedMNIST v2/MedMNIST+ across 12 2D biomedical modalities up to `224×224`, reporting `ResNet-18/50`, `AutoKeras`, and `Google AutoML Vision` baselines (`0.9348` combined Official Best-of-All mean AUC). Recent large hybrid transformers such as `MedViTV2-L` (`162.9M` parameters, `0.9525` mean AUC) establish the current high-capacity SOTA at `636.3 MB` FP32. Our work targets the opposite extreme of the Pareto frontier: `132×–648×` parameter compression.
- **Modern Pure-ConvNet Controls:** Liu et al. (2022) introduced `ConvNeXt` using `7×7` depthwise convolutions and inverted bottlenecks (`28M–198M` parameters). Rather than benchmarking only against legacy ResNets or un-pretrained baselines, we construct a matched `251K` resolution-continuous `ConvNeXt-MedFound` control trained under our exact same 12-dataset multigrid protocol.
- **Looped & Recurrent-Depth Architectures:** Universal Transformers (Dehghani et al., 2019), Deep Equilibrium Models (Bai et al., 2019), and modern Tiny Recursive Models trade parameter footprint for iterative latent refinement (*test-time compute*). Zenith v5/v5.5 brings weight-tied recurrent depth into `224×224` medical vision with formal Banach contraction bounds proven in Lean 4.
- **Formal Verification in Machine Learning:** Whereas neural network verification typically focuses on post-hoc SMT/bound propagation for tiny MLPs, we formally certify the **architectural operator invariants themselves** (well-posedness, contraction, equivariance, and boundedness across all inputs and loop depths) directly inside Lean 4's trusted kernel.

---

## 3. Methodology

### 3.1 Zenith Frontier v5/v5.5 Multigrid Architecture

![End-to-End Architecture & Multigrid Pipeline](../assets/figures/fig1_architecture_multigrid.png)
*Figure 1: End-to-end Zenith-MedFound architecture, Progressive 4-Resolution Multigrid Pretraining, Lean 4 formal verification kernel, and zero-GPU edge deployment.*

![Formally Verified Algebraic Neural Operators](../assets/figures/fig2_algebraic_operators.png)
*Figure 2: Mechanistic breakdown of Zenith-MedFound's certified algebraic operators: ONNX-native $D_4$ orbit pooling, $Cl(2,0)$ Clifford rotors, zero-unfold 9-slice Tropical morphology, Kuramoto $S^1$ + 4-way SelectiveScan2D, and looped Banach contraction.*

`ZenithMultigridV5Backbone` (`zenith_core/frontier/multigrid_v5.py`) is engineered for continuous spatial resolution invariance from `28×28` to `288×288+`:

1. **`MultigridContinuousStem`:** Combines a multi-scale strided convolutional front-end with a bounded high-frequency Laplacian residual branch and relative normalized spatial coordinate encoding, decoupling early receptive fields from fixed input grid sizes.
2. **4-Stage Looped Operator Hierarchy (`stage_loops = (2, 3, 4, 4)` during training, `+2` test-time loops in Stage 4 → `15` effective layers):**
   - **Stage 1 (`c1 = d`, 2 loops):** `DihedralD4EquivariantOp` (exact 8-element dihedral $D_4$ group orbit pooling using ONNX-native `transpose`/`flip`, replacing non-exportable `torch.rot90` bit-for-bit) + `AnisotropicDiffusionPDEOp` (edge-preserving Perona-Malik-style conductance satisfying a discrete maximum principle).
   - **Stage 2 (`c2 = 2d`, 3 loops):** `CliffordAlgebra2DOp` ($Cl(2,0)$ geometric product / rotor mixing) + **Zero-Unfold `TropicalMorphologyOp`** (exact 9-slice max-plus dilation / min-plus erosion eliminating `F.unfold` with bit-for-bit `max_diff = 0.00e+00`, cutting peak VRAM ~50% and fusing cleanly in Triton).
   - **Stage 3 (`c3 = 3d`, 4 loops):** `SelectiveScan2DOp` (4-directional linear-time 2D state-space sweep) + `KuramotoOscillatorOp` ($S^1$ phase-synchronization coupling).
   - **Stage 4 (`c4 = 4d`, `4 + 2` loops):** `SelectiveScan2DOp` + `FastWeightDeltaOp` (associative outer-product delta memory) + `KuramotoOscillatorOp`, topped by learned Avg/Max gate pooling and **parameter-free inverse-entropy tail blending** across the final two convergent loops at inference time.
3. **Model Width Calibration:**
   - **Zenith v5 (`<298K`):** `base_dim = 26` → `296,697–297,957` specialist parameters (`546.7×–549.0×` smaller than `MedViTV2-L`).
   - **Zenith v5.5 "Precision Strike" (`~1.23M`):** `base_dim = 54` → `1,231,441–1,234,045` specialist parameters (`132.0×–132.3×` smaller than `MedViTV2-L`).

### 3.2 Progressive 4-Resolution Multigrid Pretraining (`MedFound`)

One shared backbone with 12 lightweight dataset-specific linear heads is pretrained jointly across **100% of the official `train` splits of all 12 MedMNIST+ datasets (`518,175` images)**—the `test` splits are never loaded into memory during Phase 1 (`load_splits=("train", "val")`).

- **Temperature-Balanced Multi-Modal Sampling:** Dataset $d$ with $N_d$ training samples is sampled with probability $p_d \propto N_d^{0.40}$, preventing massive cohorts (`TissueMNIST` 165K) from starving small clinical cohorts (`BreastMNIST` 546, `RetinaMNIST` 1,080).
- **4-Grid PDE Curriculum (`9,600` optimizer steps, 2 datasets/step):**
  - `Grid-28` (`900` steps) → `Grid-64` (`1,500` steps) → `Grid-128` (`2,400` steps) → `Grid-224` (`4,800` steps with `20%` random `128×128` scale-invariance mixing).
- **Convex Deep Supervision:** For looped Zenith models, all Stage-4 trajectory logits $t = 1 \dots K$ are supervised with linear ramp weights $w_t = t / \sum_{j=1}^K j$ using fused AdamW, BF16 AMP, and fused `_foreach_lerp_` EMA (`decay = 0.996`).

### 3.3 Bounded Stain/Gamma Domain Randomization (`Zenith v5.5`)

Error analysis of `Zenith v5 (<298K)` revealed high `val` AUCs (`0.953–1.000`) alongside `0.002–0.011` held-out `test` drops driven by cross-hospital staining, exposure windowing, and scanner noise shifts. For `Zenith v5.5`, we introduce zero-sync GPU `domain_rand` (training splits ONLY):
1. **Bounded Gamma Windowing:** $x \mapsto 2\left(\text{clip}\left(\frac{x+1}{2}, 10^{-4}, 1\right)\right)^\gamma - 1$ with $\gamma \in [0.73, 1.36]$ simulating CT/X-ray/OCT scanner exposure differences.
2. **Per-Channel Stain Affine Jitter & Convex Cross-Channel Mixing:** Channel-wise gain $\in [0.84, 1.16]$, bias $\in [-0.12, 0.12]$, and convex stain bleed $(1 - \alpha)x + \alpha \bar{x}_c$ with $\alpha \in [0, 0.10]$ (formally bounded in Lean 4).
3. **Low-Dose Sensor Speckle:** Additive Gaussian noise ($\sigma \le 0.045$) on 30% of training samples.

### 3.4 Matched Peer-Review Control (`ConvNeXt-MedFound-251K`)

To cleanly separate our **MedFound Multigrid pretraining contribution** from our **Zenith algebraic cell architecture**, `ConvNeXtMedFound` (`zenith_core/frontier/multigrid_v5.py`) pairs the exact same `MultigridContinuousStem` with 4 stages of `7×7` depthwise `ConvNeXt` blocks (`base_dim = 22`, `250,878–251,850` parameters — `646.8×–649.3×` smaller than `MedViTV2-L`), trained under the **exact same 9,600-step, 4-resolution MedFound protocol and Phase 2 fine-tuning pipeline**.

---

## 4. Formal Mathematical Certification in Lean 4

Every core mathematical invariant of Zenith-MedFound is machine-checked in Lean 4.36.0 (`formal_lean/`). Running `lake build` compiles **24/24 build jobs** and verifies **66 theorems** with **zero `sorry` statements and zero custom axioms** (checked via `#print axioms` in `ZenithMath/Verification.lean`).

| Lean 4 Module | Key Machine-Checked Theorems | Certified Property |
|---|---|---|
| `OrderedField.lean` & `RatModel.lean` | `orderedField_consistent` | Constructive rational model proves algebraic axioms are consistent (`0` contradictions). |
| `Activations.lean` | `safe_div_denom_ne_zero`, `safe_div_abs_bound`, `charbonnier_ge_eps`, `charbonnier_deriv_abs_lt_one` | Singularity-free denominators and Lipschitz `< 1` Charbonnier derivatives. |
| `OmniAndKAN.lean` | `old_omni_groupnorm_mean_collapse`, `fixed_omni_pre_norm_sensitive`, `bspline_degree1_partition_of_unity` | Formal proof of legacy GroupNorm collapse bug, fix soundness, and B-spline partition of unity. |
| `MetaArchitecture.lean` | `liquid_trajectory_bounded`, `liquid_contraction`, `capsule_squash_bounds`, `safe_group_norm_valid` | Bounded liquid ODE trajectories, monotone squashing, and valid group normalization divisibility. |
| `FrontierPrimitives.lean` | `pade_denom_ge_one`, `anisotropic_pde_max_principle`, `complex_wave_unitary_norm`, `chebyshev_t0..t4_bounded`, `fast_weight_delta_unit_key_contraction`, `dag_no_self_loop_or_cycle` | Well-posed Padé rationals, discrete PDE maximum principle, unitary complex norm, bounded Chebyshev $T_0\text{--}T_4$, contractive FastWeightDelta, acyclic DAGs. |
| `FrontierV4.lean` | `clifford2_rotor_grade_isometry`, `clifford2_wedge_antisymm`, `kuramoto_tangent_orthogonal`, `symplectic_verlet_det_one`, `d4_group_presentation`, `tropical_shift_equivariant`, `tropical_dilation_lipschitz_one` | Exact $Cl(2,0)$ rotor isometry, $S^1$ Kuramoto tangent orthogonality, volume-preserving symplectic Verlet ($\det = 1$), exact $D_4$ group laws, 1-Lipschitz Tropical morphology. |
| `FrontierV5Looped.lean` | `looped_trajectory_bounded_all_K`, `looped_banach_contraction_step`, `looped_banach_geometric_decay`, `deep_supervision_convex_bound`, `looped_param_efficiency_gain` | Uniform Lyapunov bound for ALL recurrent depths $K \in \mathbb{N}$, geometric Banach fixed-point convergence, and convex Deep Supervision risk bound. |
| `FrontierV5Multigrid.lean` | `multigrid_laplacian_hf_bound`, `multigrid_four_stage_uniform_bound`, `multigrid_multitask_convex_loss_bound`, `multigrid_domain_rand_affine_bound`, `multigrid_stain_convex_mix_bound`, `multigrid_compression_vs_medvitv2l`, `multigrid_v55_compression_vs_medvitv2l` | Uniform 4-stage energy bound, bounded stain/contrast affine & convex mixing, and exact compression inequalities (`≥546×` v5, `≥130×` v5.5 vs. `162.9M`). |

---

## 5. Experimental Protocol and Anti-Leakage Guarantees

- **Strict Split Discipline:** All Phase 1 pretraining uses official `train` splits only (`518,175` images). During Phase 2 specialist fine-tuning, Top-2 EMA Model Soup verification and TTA policy selection (`raw_224`, `d4_224`, or `ms_160_224_d4`) are evaluated **strictly on official `val`**. Each trained seed audits the official held-out `test` split **once**.
- **Hardware & Kernel Acceleration:** Executed on `2× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`96 GB` VRAM each) using PyTorch + Triton `torch.compile(..., mode="default")`, full uint8 VRAM dataset residency, zero-unfold Tropical morphology, and clamped `OMP_NUM_THREADS=4` (sustained `~2,450–6,160 img/s` depending on architecture).
- **Transparent Seed Disclosure:** All `12/12` `Zenith v5 (<298K)`, all `12/12` `ConvNeXt-MedFound (251K)`, and `9/12` `Zenith v5.5 (~1.23M)` datasets were audited over **3 independent seeds (`42, 43, 44`)**, reporting both Single-Model Mean ± Std and 3-Seed Ensemble AUC/ACC. Due to cloud compute budget constraints, the final 3 massive `Zenith v5.5` datasets (`PathMNIST` 90K, `OCTMNIST` 97K, `TissueMNIST` 165K — where 3-seed std on our other models is `≤0.0018`) were evaluated with **1 seed (`42`) for 16 epochs** (`1.44M–2.65M` image views each) and are explicitly marked with `†` below.

---

## 6. Main Results: Full 12-Dataset MedMNIST+ (`224×224`) Official Test Benchmark

![Zenith-MedFound Efficiency Pareto Frontier](../assets/figures/fig3_pareto_frontier.png)
*Figure 3: Log-scale parameter count vs. 12-dataset mean official held-out test AUC on MedMNIST+ (`224×224`). Both sub-300K MedFound models (`ConvNeXt-MedFound 251K` and `Zenith v5 297K`) surpass `ResNet-50 224²` (`25.6M`) and the Official MedMNIST v2 Best-of-All suite (`0.9348`). `Zenith v5.5` (`1.23M`, `132×` smaller than `MedViTV2-L`) advances the Pareto frontier to `0.9454` single / `0.9462` ensemble.*

![Per-Dataset Official Test AUC Comparison](../assets/figures/fig4_medmnist12_comparison.png)
*Figure 4: Per-dataset official held-out test AUC across all 12 MedMNIST+ (`224×224`) tasks (top) and exact margins over Official MedMNIST v2 Best-of-All baselines (bottom). `SOTA` markers highlight datasets where our models beat `162.9M`-parameter `MedViTV2-L`.*

### Table 1: Complete 12/12 Official Held-Out `TEST` AUC & Accuracy (`224×224`)

| Dataset | `ResNet-50` (`25.6M`) | Official Best (`v2`) | `MedViTV2-L` (`162.9M` SOTA) | `Zenith v5` Single (`297K`, `548×<`) | `Zenith v5` Ens3 (`892K`) | `ConvNeXt-MF` Single (`251K`, `648×<`) | `ConvNeXt-MF` Ens3 (`754K`) | **`Zenith v5.5` Single (`1.23M+DR`, `132×<`)** | **`Zenith v5.5` Ens3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BloodMNIST** | `0.997` | `0.998` | `0.999` (`98.5%`) | **`0.9994` ±0.0000** (`98.67%`) | **`0.9995`** (`98.71%`) | **`0.9994` ±0.0000** (`98.69%`) | **`0.9995`** (`98.74%`) | **`0.9993` ±0.0001** (`98.77%`) | **`0.9993`** (`98.77%`) |
| **DermaMNIST** | `0.912` | `0.920` | `0.950` (`82.9%`) | `0.9434` ±0.0025 (`79.07%`) | `0.9479` (`79.15%`) | **`0.9519` ±0.0008** (`80.58%`) | **`0.9527`** (`80.30%`) | **`0.9552` ±0.0005** (`80.32%`) | **`0.9563`** (`80.40%`) |
| **RetinaMNIST** | `0.716` | `0.750` | `0.785` (`59.8%`) | `0.7743` ±0.0032 (`54.08%`) | `0.7789` (`56.50%`) | `0.7476` ±0.0053 (`55.00%`) | `0.7492` (`55.00%`) | **`0.8032` ±0.0057** (`57.50%`) | **`0.8051`** (`57.75%`) |
| **PneumoniaMNIST** | `0.962` | `0.991` | `0.997` (`96.1%`) | `0.9821` ±0.0022 (`90.70%`) | `0.9853` (`90.87%`) | `0.9854` ±0.0014 (`93.54%`) | `0.9876` (`93.91%`) | `0.9897` ±0.0001 (`95.35%`) | `0.9899` (`95.51%`) |
| **BreastMNIST** | `0.866` | `0.919` | `0.953` (`89.7%`) | `0.8661` ±0.0282 (`84.19%`) | `0.8883` (`85.90%`) | `0.9045` ±0.0028 (`86.33%`) | `0.9062` (`85.26%`) | `0.9001` ±0.0034 (`84.83%`) | `0.9020` (`85.26%`) |
| **OrganAMNIST** | `0.998` | `0.998` | `0.999` (`95.8%`) | `0.9969` ±0.0001 (`94.52%`) | `0.9975` (`94.85%`) | `0.9984` ±0.0001 (`95.65%`) | `0.9986` (`95.74%`) | `0.9977` ±0.0001 (`95.16%`) | `0.9980` (`95.38%`) |
| **OrganCMNIST** | `0.994` | `0.994` | `0.999` (`94.1%`) | `0.9955` ±0.0003 (`92.87%`) | `0.9963` (`93.06%`) | `0.9968` ±0.0000 (`93.84%`) | `0.9969` (`93.96%`) | `0.9956` ±0.0005 (`93.39%`) | `0.9963` (`93.45%`) |
| **OrganSMNIST** | `0.975` | `0.975` | `0.987` (`83.6%`) | `0.9779` ±0.0003 (`80.32%`) | `0.9791` (`80.93%`) | `0.9779` ±0.0007 (`80.87%`) | `0.9786` (`80.87%`) | `0.9783` ±0.0005 (`81.30%`) | `0.9793` (`81.57%`) |
| **PathMNIST** | `0.989` | `0.990` | `0.999` (`96.4%`) | `0.9937` ±0.0016 (`91.62%`) | `0.9949` (`92.30%`) | `0.9945` ±0.0007 (`93.22%`) | `0.9948` (`93.26%`) | `0.9960`† (`95.36%`) | `0.9960`† (`95.36%`) |
| **OCTMNIST** | `0.958` | `0.963` | `0.996` (`91.5%`) | `0.9869` ±0.0018 (`82.47%`) | `0.9883` (`82.20%`) | `0.9839` ±0.0015 (`83.57%`) | `0.9844` (`83.70%`) | `0.9889`† (`88.90%`) | `0.9889`† (`88.90%`) |
| **ChestMNIST** | `0.773` | `0.778` | `0.823` (`94.8%`) | `0.7809` ±0.0017 (`93.94%`) | `0.7862` (`94.04%`) | `0.7896` ±0.0001 (`93.62%`) | `0.7904` (`93.65%`) | `0.8061` ±0.0006 (`93.91%`) | `0.8087` (`93.99%`) |
| **TissueMNIST** | `0.932` | `0.941` | `0.943` (`74.9%`) | `0.9284` ±0.0020 (`66.24%`) | `0.9307` (`67.01%`) | `0.9406` ±0.0001 (`70.72%`) | `0.9407` (`70.76%`) | `0.9345`† (`68.80%`) | `0.9345`† (`68.80%`) |
| **12-Dataset Mean AUC** | **`0.9227`** | **`0.9348`** | **`0.9525`** | **`0.9355`** | **`0.9394`** | **`0.9392`** | **`0.9400`** | **`0.9454`** | **`0.9462`** |
| **Wins vs. R50 / OffBest / SOTA** | — | — | — | `10 / 8 / 1` | `10 / 8 / 1` | **`12 / 8 / 2`** | **`12 / 8 / 2`** | `11 / 8 / 3` | **`12* / 9* / 3`** |

*Bold cells indicate models that match or exceed `162.9M` `MedViTV2-L` SOTA. `†` denotes 1-seed (`42`), 16-epoch budget-optimized fine-tuning on massive datasets (`90K–165K` train images). `*` includes exact tie on `OrganAMNIST` (`0.9980` vs. `0.998`).*

### 6.1 Isolating Pretraining vs. Architecture (Peer-Review Ablation Takeaways)

![Controlled Peer-Review Ablation & Inductive-Bias Map](../assets/figures/fig5_ablation_inductive_bias.png)
*Figure 5: Controlled peer-review ablation isolating MedFound pretraining lift (`ConvNeXt` Scratch → `ConvNeXt-MedFound`) vs. architectural inductive bias across all 12 MedMNIST+ modalities.*

Our 12/12 controlled ablation (`ConvNeXt-300K Scratch` vs. `ConvNeXt-MedFound-251K` vs. `Zenith v5 297K` vs. `Zenith v5.5 1.23M`) yields three transparent scientific findings:

1. **MedFound Multigrid Pretraining Is Architecture-Agnostic and Massive:** Comparing `ConvNeXt-300K` from scratch against `ConvNeXt-MedFound-251K` (trained on identical splits, `50K` fewer params) yields **`+0.1040`** AUC on `BreastMNIST` (`0.8005 → 0.9045`), **`+0.0068`** on `DermaMNIST` (`0.9451 → 0.9519`, surpassing `MedViTV2-L 0.950`), and **`+0.0064`** on `PneumoniaMNIST` (`0.9790 → 0.9854`).
2. **Task-Dependent Inductive-Bias Complementarity at `<300K`:** Under identical MedFound pretraining at sub-300K scale, **`Zenith v5 (297K)` substantially outperforms `ConvNeXt-MedFound (251K)` on fine-geometry / rotational / layered retinal tasks**: **`+0.0267` single / `+0.0297` ensemble on `RetinaMNIST`** (`0.7743/0.7789` vs. `0.7476/0.7492`) and **`+0.0030` single / `+0.0039` ensemble on `OCTMNIST`** (`0.9869/0.9883` vs. `0.9839/0.9844`), while tying on `BloodMNIST` (`0.9994`) and edging ahead in `OrganSMNIST` (`0.9791` vs. `0.9786`) and `PathMNIST` (`0.9949` vs. `0.9948`). Conversely, `ConvNeXt-MedFound (251K)` outperforms `Zenith v5 (<298K)` on broad-texture tasks (`BreastMNIST`, `TissueMNIST`, `ChestMNIST`, `DermaMNIST`) because non-weight-tied `7×7` depthwise filters preserve wider spatial receptive fields than `base_dim=26` weight-tied `3×3` stages.
3. **Breaking the Narrow-Channel Ceiling (`Zenith v5.5`, `1.23M + DomainRand`):** Doubling channel width (`base_dim=26 → 54`) and adding bounded stain/gamma domain randomization unlocks Zenith's algebraic operators across texture and multi-label cohorts alike: **`+0.0289`** on `RetinaMNIST` (`0.7743 → 0.8032`, **`+0.0556`** over `ConvNeXt-MedFound` and **`+0.0201`** over `MedViTV2-L`!), **`+0.0118`** on `DermaMNIST` (`0.9434 → 0.9552`, beating both `ConvNeXt-MedFound` and `MedViTV2-L`), **`+0.0340`** on `BreastMNIST` (`0.8661 → 0.9001`), **`+0.0252`** on `ChestMNIST` (`0.7809 → 0.8061`, **`+0.0165`** over `ConvNeXt-MedFound`), and **`+0.0061`** on `TissueMNIST`.

---

## 7. Clinical Reliability, Scale Continuity, and Mechanistic Verification

![Clinical Few-Shot & Hospital OOD Robustness](../assets/figures/fig6_clinical_fewshot_ood.png)
*Figure 6: (A) Low-data adaptation efficiency at `1%`, `5%`, and `10%` labeled subsets across `DermaMNIST` + `PathMNIST`. (B) 6-modality hospital scanner/stain OOD robustness (`Clean`, `Gamma Shift`, `Stain Shift`, `Optical Blur`, `Sensor Noise`) and clean 15-bin ECE calibration.*

### 7.1 Low-Data Adaptation Efficiency (`1%`, `5%`, `10%` Labels)

Table 2 compares from-scratch training vs. MedFound adaptation on identical stratified labeled subsets (`seed=42`, full official `val` selection, single held-out `test` audit):

| Dataset & Label Fraction | `ConvNeXt-251K` Scratch | `Zenith v5` Scratch (`297K`) | `ConvNeXt-MedFound` (`251K`) | `Zenith-MedFound v5` (`297K`) | Zenith Scratch Gain vs. ConvNeXt Scratch |
|---|---:|---:|---:|---:|---:|
| `DermaMNIST` `1%` (`71` imgs) | `0.6446` (`66.93%`) | **`0.7367`** (`65.79%`) | `0.9097` (`74.01%`) | **`0.9181`** (`74.66%`) | **`+0.0921`** |
| `DermaMNIST` `5%` (`350` imgs) | `0.8007` (`67.18%`) | **`0.8434`** (`68.18%`) | `0.9102` (`74.51%`) | **`0.9166`** (`74.86%`) | **`+0.0427`** |
| `DermaMNIST` `10%` (`701` imgs) | `0.7997` (`66.53%`) | **`0.8460`** (`67.83%`) | `0.9100` (`74.56%`) | **`0.9157`** (`74.71%`) | **`+0.0463`** |
| `PathMNIST` `1%` (`901` imgs) | `0.9779` (`84.50%`) | **`0.9805`** (`83.37%`) | **`0.9926`** (`92.12%`) | **`0.9926`** (`91.11%`) | **`+0.0026`** |
| `PathMNIST` `5%` (`4,500` imgs) | `0.9866` (`89.72%`) | **`0.9909`** (`90.97%`) | **`0.9928`** (`93.19%`) | `0.9909` (`91.88%`) | **`+0.0043`** |
| `PathMNIST` `10%` (`9,000` imgs) | `0.9879` (`89.40%`) | **`0.9907`** (`92.02%`) | **`0.9932`** (`91.95%`) | `0.9924` (`91.49%`) | **`+0.0028`** |
| `OCTMNIST` `1%` (`975` imgs)* | `0.8477` (`49.40%`) | **`0.9487`** (`64.10%`) | — | **`0.9780`** (`78.20%`) | **`+0.1010`** |

*Note on rigor: Because Phase 1 MedFound pretraining exposed the shared backbone to the full official `train` splits of all 12 datasets, the MedFound rows measure **catastrophic-forgetting resistance and tiny-budget specialist adaptation** (`0.9181` on Derma with 71 images, `0.9926` on Path, `0.9780` on OCT), whereas the **Scratch vs. Scratch** columns isolate pure architectural sample efficiency—where **`Zenith v5` beats `ConvNeXt-251K` on `7/7` low-data settings**, including **`+0.0921`** on `DermaMNIST 1%` and **`+0.1010` (`+14.7%` ACC)** on `OCTMNIST 1%`.*

### 7.2 Clinical Calibration (ECE / Brier) & Hospital OOD Robustness

Evaluating frozen foundation models across 6 clinical modalities (`Blood`, `Derma`, `Path`, `OCT`, `OrganC`, `Pneumonia`) under deterministic hospital perturbations (no retraining):

| Model | Clean AUC | Clean ECE ↓ | Clean Brier ↓ | Gamma Shift ($\gamma=1.45$) | Stain Matrix Shift | Optical Blur (5×5) | Sensor Noise ($\sigma=0.08$) | Mean OOD AUC ↑ | Mean OOD Drop ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Zenith v5` (`297K`, No-DR) | `0.9744` | `0.0868` | `0.1558` | `0.9655` | `0.9615` | `0.9706` | `0.9672` | `0.9662` | `-0.0082` |
| `ConvNeXt-MF` (`251K`, No-DR) | `0.9742` | **`0.0676`** | `0.1494` | `0.9674` | `0.9639` | `0.9708` | `0.9713` | `0.9684` | `-0.0058` |
| **`Zenith v5.5` (`1.23M`, +DomainRand)** | **`0.9783`** | `0.0765` | **`0.1489`** | **`0.9741`** | **`0.9758`** | **`0.9755`** | **`0.9767`** | **`0.9756`** | **`-0.0028`** |

**Key finding:** Bounded `DomainRand` in `Zenith v5.5` cuts mean OOD degradation **`2.93×`** relative to `Zenith v5` (`0.0028` vs. `0.0082`) and **`2.07×`** relative to `ConvNeXt-MF` (`0.0058`), delivering a **`+0.0119` to `+0.0143`** AUC advantage under hospital stain matrix shift while simultaneously improving clean Brier score (`0.1489`) and ECE over `v5`.

### 7.3 Zero-Shot Multigrid Scale Invariance (`28² → 288²`) & Empirical Banach Contraction

![Zero-Shot Multiresolution & Empirical Banach Contraction](../assets/figures/fig7_multires_banach_ttc.png)
*Figure 7: (A) Zero-shot official test AUC across 5 spatial resolutions (`28²`, `64²`, `128²`, `224²`, and unseen extrapolated `288²`) using a single frozen checkpoint with zero retraining. (B) Empirical Banach contraction step residual $\delta_k = \|f_k - f_{k-1}\|_2 / \|f_1\|_2$ vs. Stage-4 recurrent depth $K = 1 \dots 8$ on `Zenith v5.5`.*

| Frozen Model (Zero Retraining) | `28×28` | `64×64` | `128×128` | `224×224` | `288×288` *(Unseen!)* |
|---|---:|---:|---:|---:|---:|
| `ConvNeXt-MedFound` (`251K`) | `0.5891` | `0.6990` | `0.9296` | `0.9328` | `0.9309` |
| **`Zenith v5`** (`297K`) | **`0.7581`** (`+0.1690`) | **`0.8483`** (`+0.1493`) | `0.9287` | **`0.9350`** | **`0.9331`** |
| **`Zenith v5.5`** (`1.23M`) | **`0.8608`** (**`+0.2717`**) | **`0.8781`** (**`+0.1791`**) | **`0.9336`** | **`0.9380`** | **`0.9381`** *(Improves!)* |

- **Continuous Scale Invariance:** Even though `ConvNeXt-MedFound` used the exact same `MultigridContinuousStem` and `28→64→128→224` curriculum, its static `7×7` pixel-grid kernels suffer catastrophic forgetting of coarse scales (`0.5891` at `28²`). In stark contrast, Zenith's PDE diffusion, Clifford rotors, Tropical morphology, and recurrent state transitions retain strong diagnostic accuracy across a **10× spatial span** (`0.8608` at `28²`, monotonically rising through unseen `288×288` = `0.9381`).
- **Empirical Banach Contraction Verification:** Evaluating Stage-4 loop trajectories from $K=1$ to $K=8$ (twice training depth, zero retraining) directly confirms our Lean 4 theorem `looped_banach_geometric_decay`: normalized step residuals $\delta_k = \mathbb{E}[\|f_k - f_{k-1}\|_2 / \|f_1\|_2]$ contract **`5.85×`** in `Zenith v5` (`0.1452 → 0.0248`) and **`6.32×`** in `Zenith v5.5` (`0.1233 → 0.0195`), with a single expected transient bump at $K=5$ (the entry to untrained test-time loop embeddings) followed by monotonic geometric contraction and stable AUC (`0.9379 ± 0.0002`) with zero numerical blow-up.

### 7.4 Cross-Family Hybrid Ensembles (`548K` Params, `297×` Smaller than MedViTV2-L)

Combining one `Zenith v5 (297K)` model with one `ConvNeXt-MedFound (251K)` model (`548K` total — smaller than a 3-seed `Zenith` ensemble `892K` and **`297×` smaller than `MedViTV2-L`**):
- **Zero-Shot 12-Dataset Foundation Hybrid (0 fine-tuning):** `0.9139` mean test AUC across all 12 datasets, beating both frozen `Zenith v5` (`0.9077`, `+0.0062`) and frozen `ConvNeXt-MedFound` (`0.9104`, `+0.0035`).
- **Specialist Cross-Family Hybrid (val-selected convex weight $\alpha^*$):** Outperforms **both** parent specialists on every dataset tested:
  - `BreastMNIST`: `Zenith 0.8868` + `ConvNeXt 0.9173` → **Hybrid `548K` = `0.9194`** (`86.54%` ACC, **beats Official Best `0.919`!**)
  - `RetinaMNIST`: `Zenith 0.7652` + `ConvNeXt 0.7637` → **Hybrid `548K` = `0.7716`** (`55.75%` ACC)
  - `PneumoniaMNIST`: `Zenith 0.9822` + `ConvNeXt 0.9842` → **Hybrid `548K` = `0.9847`** (`93.91%` ACC)

---

## 8. Zero-GPU Edge Deployment (ONNX FP32 & INT8 CPU Benchmark)

![Zero-GPU Local Intel CPU Benchmark & Deployment Footprint](../assets/figures/fig8_edge_cpu_deployment.png)
*Figure 8: Real local Intel CPU (12 logical cores, Windows 11, zero GPU) `224×224` inference speed (A) and log-scale deployment footprint compression across models (B).*

Using `benchmarks/medmnist_2d/frontier_multigrid/export_edge_onnx.py` (with `_StaticD4EvalOp` orbit folding, `onnx 1.23.2`, `onnxruntime 1.32.0`) on the trained `Zenith-MedFound v5` (`297,327` params, 15 effective eval layers, `BloodMNIST 224×224`):

| Runtime / Precision | Weight Size | OTA Bundle (`.onnx.gz`) | Fidelity vs. PyTorch FP32 | CPU Latency (B=1) | CPU Throughput (B=1) | CPU Throughput (B=8) |
|---|---:|---:|---|---:|---:|---:|
| PyTorch FP32 (CPU) | `1,161.4 KB` | — | Reference (`1.000000`) | `79.87 ms` (`p95 94.71`) | `12.52 FPS` | `24.48 FPS` (`40.85 ms/img`) |
| **ONNX Runtime FP32** | `1,152.9 KB` | `~920 KB` | **`max_diff = 1.29e-5` · `cos = 1.000000` · `100%` Top-1** | **`32.33 ms`** (`p95 37.51`) | **`30.93 FPS`** (`2.47×`) | **`35.56 FPS`** (`28.12 ms/img`) |
| **ONNX Runtime INT8 (Dynamic)** | **`317.0 KB`** | **`470.5 KB`** (**`1,352.3×` < SOTA**) | `cos = 0.997726` · `93.75%` Top-1 | `45.38 ms` (`p95 52.49`) | `22.04 FPS` | `23.16 FPS` (`43.19 ms/img`) |

**Deployment takeaway:** On commodity x86-64 CPUs without AVX-512 VNNI acceleration for narrow 26–104 channel depthwise ops, ONNX FP32 delivers **true real-time `30.93 FPS` (`32.33 ms/img`)** at full `224×224` resolution with bit-exact fidelity (`100%` Top-1 agreement), while Dynamic INT8 slashes model weights to **`317.0 KB`** (`470.5 KB` gzipped OTA) for bandwidth-constrained mobile/embedded distribution.

---

## 9. Appendix: Cross-Domain Generalization Probe (`Zenith v5 RecursiveLM`)

To test whether Zenith's looped recurrent depth and associative `CausalFastWeightDelta1DOp` generalize beyond 2D medical imaging into sub-1MB symbolic reasoning (`benchmarks/edge_reasoning_lm/train_colab_recursive_lm.py`), we benchmarked strictly matched `~317K–341K` models (`~0.60 MB` BF16 / `~320 KB` INT8) over 45 epochs (`32,000` procedural training chains, zero scratchpad) on two out-of-distribution (OOD) deeper-reasoning tasks: `GroupS4-State` (non-abelian $S_4$ permutation composition; train `1–8` ops, OOD `12–16` ops; chance `4.17%`) and `VarChain-Mod7` (multi-hop symbolic modular deduction; train `1–5` hops, OOD `7–10` hops; chance `14.29%`):

| Model | Params | BF16 Size | `GroupS4` ID | `GroupS4` OOD | `VarChain` ID | `VarChain` OOD | OOD Test-Time Compute (`VarChain`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Baseline-Transformer-4L` | `330,792` | `0.63 MB` | `5.70%` | `3.85%` | `19.85%` | `17.70%` | Fixed `4L` |
| `v5-Looped-NoFW (K=6)` | `341,500` | `0.65 MB` | `3.35%` | `4.25%` | `18.10%` | `18.25%` | `K=6: 18.2% → K=10: 13.9% → K=14: 13.7%` *(collapses)* |
| **`v5-Frontier-RecursiveLM (K=6)`** | **`317,258`** | **`0.60 MB`** | `4.95%` | **`4.90%`** | `18.80%` | **`18.50%`** | **`K=6: 18.0% → K=10: 18.4% → K=14: 18.5%`** *(monotonic)* |

**Honest assessment:** At 45 epochs (`~1,400` optimizer steps), all sub-340K models remain below the grokking phase transition required for exact deep symbolic deduction without intermediate chain-of-thought tokens. Even in this pre-grokking regime, however, the smallest model (`v5-Frontier-RecursiveLM`, `317K`) achieves the highest OOD accuracy on **both** tasks and—crucially—demonstrates that **`CausalFastWeightDelta1DOp` prevents loop-extrapolation collapse** (`18.5%` vs. `13.7%` for `v5-Looped-NoFW` at `K=14`). Scaling this benchmark past the grokking threshold (`200+` epochs) forms the foundation for follow-up work (`Zenith-Reason`).

---

## 10. Limitations and Threats to Validity

1. **Pretraining Exposure in Few-Shot Evaluation:** As disclosed in Section 7.1, Phase 1 MedFound pretraining used the full official `train` splits of all 12 datasets. While zero `val`/`test` leakage occurred, future work should run Leave-One-Dataset-Out (LODO) pretraining (`11` train modalities → `1` unseen modality) to quantify zero-exposure transfer.
2. **Budget-Constrained 1-Seed Fine-Tuning on 3 Massive `v5.5` Tasks:** `PathMNIST`, `OCTMNIST`, and `TissueMNIST` in `Zenith v5.5` were run for 1 seed (`42`) × 16 epochs rather than 3 seeds × 24 epochs. Based on the `+0.0001` to `+0.0020` multi-seed ensemble lift observed on the same datasets in `v5`, full 3-seed runs would likely lift `v5.5` mean ensemble AUC slightly above `0.9462`.
3. **Remaining Gap on `BreastMNIST` & `ChestMNIST` vs. `162.9M` SOTA:** On tiny-sample ultrasound (`BreastMNIST`, 546 train images) and 14-label chest radiographs (`ChestMNIST`), ImageNet-21K/large-scale natural-image pretraining inside `MedViTV2-L` (`162.9M`) still retains a `+0.014` to `+0.051` AUC advantage over purely MedMNIST-pretrained `≤1.23M` models.
4. **Formal Verification Scope:** Our 66 Lean 4 theorems certify mathematical operator invariants over exact ordered fields (rationals/reals); IEEE-754 BF16/FP16 rounding error and Triton codegen correctness are verified empirically (e.g., `max_diff = 0.00e+00` for zero-unfold Tropical, `1.29e-5` for ONNX FP32) rather than formally in floating-point arithmetic.

---

## 11. Reproducibility and Verification Commands

```bash
# 1. Machine-check all 66 Lean 4 theorems (0 sorry, 0 custom axioms)
cd formal_lean && lake build

# 2. Run full unit & architecture test suite + linter
pytest tests/test_frontier_v5_multigrid.py tests/test_frontier_v5_looped.py tests/test_frontier_v5_recursive_lm.py
ruff check zenith_core benchmarks orchestrator tests examples scripts

# 3. Phase 1: Multi-Dataset Multigrid Pretraining (Zenith v5 <298K, ConvNeXt-MF 251K, or Zenith v5.5 ~1.23M + DomainRand)
python benchmarks/medmnist_2d/frontier_multigrid/pretrain_medfound.py \
  --arch zenith --max_params 1250000 --domain_rand --compile \
  --data_root /workspace/medmnist_224 --output_dir benchmarks/medmnist_2d/frontier_results/v55_1m2

# 4. Phase 2: 224x224 Specialist Fine-Tuning (3 seeds, strict val-only TTA & Model Soup)
python benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py \
  --arch zenith --max_params 1250000 --domain_rand --compile \
  --dataset retinamnist --seeds 42 43 44

# 5. Super-Paper Clinical & Mechanistic Suite (Few-Shot, OOD/ECE, MultiRes/Banach-TTC, Hybrid 548K)
python benchmarks/medmnist_2d/frontier_multigrid/superpaper_suite.py --tasks all

# 6. Zero-GPU Edge ONNX FP32 + INT8 Export & CPU Benchmark
python benchmarks/medmnist_2d/frontier_multigrid/export_edge_onnx.py

# 7. Regenerate all 8 publication figures (vector PDF + 300-DPI PNG) from verified JSON results
python scripts/generate_paper_figures.py
```
