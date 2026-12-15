# Pre-Registered External Clinical Validation Protocol (H6 — Zero Adaptive Overfitting)

**Status:** Pre-registered and committed BEFORE any external dataset download, preprocessing run, or model evaluation.  
**Purpose:** Test whether frozen `Zenith-MedFound` and `ConvNeXt-MedFound` checkpoints—trained exclusively on MedMNIST+ (`train`/`val` splits only, zero exposure to external cohorts)—generalize to genuinely independent clinical datasets never used during architecture selection, `Zenith v5.5` design, or hyperparameter tuning.

---

## 1. Non-Negotiable Anti-Leakage & Pre-Registration Rules
1. **Zero retraining / zero tuning on external data:** Every model evaluated under this protocol is **strictly frozen**. No fine-tuning, no threshold tuning on external labels, no architecture selection, and no TTA selection on external test metrics.
2. **Primary metric is threshold-free single-pass ROC-AUC (`raw`, no TTA)**, with **95% stratified bootstrap confidence intervals (`B = 2,000` resamples, `seed = 2026`)** and **paired bootstrap / DeLong significance tests** comparing `Zenith v5.5 (1.23M+DR)`, `Zenith v5 (297K)`, and `ConvNeXt-MF (251K)`.
3. **Complete transparency on negative results:** Domain-shift drops, miscalibration (15-bin ECE), or failure to generalize across acquisition devices will be reported verbatim in `docs/RIGOR_AUDIT.md`.

---

## 2. Candidate External Datasets Verified by Source, License, and Label Compatibility

| Priority | Modality | MedMNIST+ Source (Excluded) | Independent External Cohort | License & Citation | Sample Size | Exact Label Mapping to Frozen Head | Direct Acquisition |
|---|---|---|---|---|---|---|---|
| **Tier 1 (Execute in Fase A)** | Breast Ultrasound | BUSI (Al-Dhabyani et al., Egypt, 780 imgs) | **BUS-BRA** (Gómez-Flores et al., Brazil, *Medical Physics* 2024) | **CC-BY-4.0** · DOI `10.5281/zenodo.8231412` | 1,875 biopsy-proven images (1,064 patients: 1,268 benign, 607 malignant) | `MedMNIST BreastMNIST` head: class `0 = malignant`, class `1 = normal, benign`. Map BUS-BRA `Pathology == "malignant" -> 0`, `Pathology == "benign" -> 1`. Primary score: `P(class 1)` vs `y in {0, 1}` (equivalently `1 - P(class 0)`). | `https://zenodo.org/records/8231412/files/BUSBRA.zip` |
| **Tier 2 (Execute if mirror accessible)** | Clinical Dermatology | HAM10000 / ISIC 2018 (Tschandl et al., dermatoscope, 10,015 imgs) | **PAD-UFES-20** (Pacheco et al., Brazil, *Data in Brief* 2020) | **CC-BY-4.0** · DOI `10.17632/zr7vgbcyr2.1` | 2,298 clinical smartphone images (6 diagnostic classes; 58.4% biopsy-proven) | `MedMNIST DermaMNIST` 7-class head: keep exact 5 overlapping classes `ACK -> 0 (akiec)`, `BCC -> 1 (bcc)`, `SEK -> 2 (bkl)`, `MEL -> 4 (mel)`, `NEV -> 5 (nv)`; exclude `SCC` (not in HAM10000). Renormalize softmax over `{0, 1, 2, 4, 5}` and report 5-class macro OvR ROC-AUC + binary malignant (`{BCC, MEL}`) vs benign (`{ACK, SEK, NEV}`) AUC. Note: severe cross-device shift (smartphone clinical photo vs polarized dermoscopy). | Mendeley Data `10.17632/zr7vgbcyr2.1` |
| **Tier 3 (Documented candidate)** | Peripheral Blood Microscopy | PBC (Acevedo et al., Hospital Clínic Barcelona, 17,092 imgs) | **Raabin-WBC** (Kouzehkanan et al., Iran, *Sci. Rep.* 2022) | **CC-BY-4.0** · `raabindata.com/free-data/` | ~14,514 double-labeled cropped WBCs (5 classes) | `MedMNIST BloodMNIST` 8-class head: map exact 5 overlapping classes `Basophil -> 0`, `Eosinophil -> 1`, `Lymphocyte -> 4`, `Monocyte -> 5`, `Neutrophil -> 6`. Renormalize softmax over `{0, 1, 4, 5, 6}` and report 5-class macro OvR ROC-AUC. | Official portal `raabindata.com/free-data/` |
| **Tier 3 (Documented candidate)** | Diabetic Retinopathy Fundus | DeepDRiD (Liu et al., China, 1,600 imgs) | **IDRiD / Messidor-2** | CC-BY-4.0 (IDRiD IEEE DataPort) | 516 (IDRiD) / 1,748 (Messidor-2) | `MedMNIST RetinaMNIST` 5-level ICDR grading (`0..4`). Macro OvR ROC-AUC + referable DR (`grade >= 2`) binary ROC-AUC. | Requires portal registration (not automated in Fase A). |

---

## 3. Exact Frozen Preprocessing & Inference Specification (Tier 1: BUS-BRA)
1. **Input decoding:** Read each PNG image listed in `bus_data.csv` from `BUSBRA.zip` as 8-bit grayscale (`L`), replicate to 3 channels (`[3, H, W]`) to match `BreastMNIST` preprocessing (`multigrid_data.py:165-166`).
2. **Spatial resize:** Resize directly to `224 × 224` using bilinear interpolation (`PIL.Image.Resampling.BILINEAR`), matching MedMNIST+ `size=224` full-frame ultrasound resizing (no bounding-box cropping using ground-truth masks, to prevent mask leakage).
3. **Intensity normalization:** Exact `MedMNISTPlusDataset.fetch_batch` transform (`multigrid_data.py:164`): `x_float = uint8_img / 127.5 - 1.0` in `[-1.0, 1.0]`.
4. **Frozen models evaluated (all zero-retraining on BUS-BRA):**
   - **Phase 1 Multi-Dataset Backbones (zero-shot `breastmnist` head, already published on HF prior to this audit):**
     - `zenith_medfound_v5_297k.pt` (`297K` params, No-DR)
     - `convnext_medfound_251k.pt` (`251K` params, No-DR)
     - `zenith_medfound_v55_1m2_dr.pt` (`1.23M` params, +DomainRand)
   - **Phase 2 Specialists (strictly `val`-selected seeds from H4 L4 run, frozen before touching BUS-BRA):**
     - `breastmnist` `zenith_v5` (`val`-selected seed), `convnext_mf` (`val`-selected seed), `zenith_v55` (`val`-selected seed).
5. **Reported metrics:**
   - Primary: single-pass (`raw`, no TTA) ROC-AUC with 95% stratified bootstrap CI (`B = 2,000`, `seed = 2026`), plus patient-level clustered bootstrap 95% CI (resampling by `ID` / patient ID so multiple views of the same patient stay together!).
   - Secondary: accuracy at 0.5 threshold, balanced accuracy (bACC), 15-bin ECE, Brier score, and paired DeLong + paired bootstrap p-values (`Zenith v5.5` vs `Zenith v5` vs `ConvNeXt-MF`).
   - Also check image-hash overlap between BUS-BRA and MedMNIST+ `BreastMNIST` (`train`/`val`/`test`) to confirm `0` duplicate images.
