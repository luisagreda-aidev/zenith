# Auditoría de Rigor Científico — Zenith-MedFound (Fase A)

> **Estado:** Fase A — Investigación en curso (Evidencia local/fuentes primarias completada; experimentos GPU/Linux listos para ejecutarse en Colab L4).  
> **Reglas aplicadas:** No se modificó ninguna cifra del paper, README ni web; no se borró ni sobrescribió ningún archivo en `benchmarks/medmnist_2d/frontier_results/`; no se realizó `git push`, deploy ni subida a Hugging Face.

## Proveniencia de Ejecución Local
- **Commit base:** `023c7cee5319025f7216f7a81753e2c2e91e8633`
- **Comando:** `C:\Users\luisa\Desktop\zenith\scripts\rigor_audit\run_phase_a_local_analysis.py`
- **Entorno:** `Windows-11-10.0.26300-SP0` · PyTorch `2.15.0+cpu` · UTC `2026-12-15T04:44:27Z`
- **Artefacto JSON fuente:** `benchmarks/medmnist_2d/rigor_audit/h1_h3_h5_h7_h10_local.json`

## Resumen Ejecutivo por Hipótesis (H1–H11)

| Hipótesis | Veredicto Actual | Evidencia Verificada (Local / Fuentes Primarias) | Acción Propuesta (Fase B) |
|---|---|---|---|
| **H1. Sesgo de selección en campeones** | **CONFIRMADA** | Dentro de cada `(dataset, familia)`, elegir semilla por `test_tta_auc` cambia la semilla en **19/36** (optimismo medio `+0.0015`, máx `+0.0117`). Entre familias (lista del notebook Colab), elegir por `test` en vez de regla C1 (`val`-mean familia + `val`-best semilla) cambia la **familia ganadora en 7/12 datasets** y produce optimismo medio **`+0.0048`** (máx **`+0.0384`** en `retinamnist`). | Implementar `scripts/select_champions.py` estrictamente por `val` (C1) y regenerar lista del notebook/web. |
| **H2. Varianza intra-semilla vs entre-semillas** | **PENDIENTE L4** | Discrepancia ya observada en `breastmnist` ConvNeXt s43: `0.9084` (RTX 6000) vs `0.8929` (L4), diferencia `0.0155` frente a `±0.0028` publicado (`5.5×` mayor). Script `run_phase_a_gpu.py --only h2_variance` listo para correr 5× repeticiones de la misma semilla (`nondet+compile` vs `--deterministic`) en L4. | Si `std_intra ≈ std_inter`, reportar explícitamente en paper y añadir bandera `--deterministic` (C3). |
| **H3. ¿Validación predice test?** | **PARCIALMENTE REFUTADA (intra-dataset débil); CV-5 PENDIENTE L4** | El Spearman agrupado (`rho=0.9409`, `p=7.98e-49`) es engañoso por mezclar datasets fáciles y difíciles. **Intra-dataset**, la media de Spearman es solo **`0.3515`** (mediana `0.4657`): negativa en `pathmnist` (`-0.6124`), `bloodmnist` (`-0.4009`) y `octmnist` (`-0.0909`), y **constante (`1.0000`)** en `organamnist` y `organcmnist`. Concordancia por pares de semillas dentro de familia: **`31/57 (54.4%)`** (casi azar). Falta CV-5 sobre `train+val` en L4. | Reportar debilidad predictiva del split `val` oficial; usar CV-5 en datasets pequeños si estabiliza la elección de familia. |
| **H4. Significancia de "supera a"** | **PENDIENTE L4 (código listo)** | Confirmado que `finetune_assault.py` descartaba `_test_probs`. Ya se añadió `--save_probs` (`.npz` fuera de git) y `scripts/rigor_audit/bootstrap_ci.py` (bootstrap estratificado ≥2000 + DeLong pareado). Nota crítica ya verificada: en `BloodMNIST`, `MedViTV2-L` reporta `0.999` (3 decimales, rango real `[0.9985, 0.9995)`), por lo que `0.9993–0.9994` **no** demuestra superioridad estadística. | Recalcular todos los conteos "supera N/12" exigiendo `IC95_inf > ref` y usar "comparable" cuando el IC cruce la referencia (C2, C4, C5). |
| **H5. Protocolo de las referencias** | **CONFIRMADA (desajuste grave + errores de transcripción en ACC)** | Verificado directo en los 3 PDFs primarios: (1) **MedMNIST v2** (`arXiv:2110.14795`, p. 6): `ResNet-50 (224)` usa imágenes **`28×28` reescaladas a 224**, NO 224 nativo. (2) **MedViTV2-L** (`arXiv:2502.13693`, §4.2 pp. 12–14, Tabla 5): sigue protocolo MedMNIST v2 (`28→224`, modelo único, sin TTA ni ensamble) y **las 12 cifras de ACC en `multigrid_data.py` y Tabla 2 del paper NO coinciden con la Tabla 5 actual** (ej. BloodMNIST ACC real es `98.7%`, no `98.5%`; PathMNIST `97.7%`, no `96.4%`). (3) **MedMNIST+** (`arXiv:2404.15786v3`, Doerrich et al., Tablas S1–S12, 224 nativo, 3 semillas sin TTA): `ResNet-18 (11.2M)` logra **`0.9451`**, `DenseNet-121 (8.0M)` **`0.9503`**, `VGG16` **`0.9530`**. Sin TTA (`test_raw_auc`), nuestras medias son: `v5=0.9337`, `ConvNeXt-MF=0.9378`, `v5.5=0.9425`. | Cambiar la métrica principal del paper/README a **modelo único sin TTA (`test_raw_auc`)**, añadir **Doerrich et al. (224 nativo)** como comparador justo, corregir las 12 ACC de MedViTV2-L y aclarar explícitamente la diferencia de resolución con MedMNIST v2/MedViTV2 (C4). |
| **H6. Sobreajuste adaptativo al test** | **CONFIRMADA (historial) / VALIDACIÓN EXTERNA PENDIENTE L4** | Confirmado verbatim en `.agent_memory/DECISIONS_ADR.md` (ADR-005) y en `paper/latex/zenith_medfound_paper_en.tex:185`: `Zenith v5.5` (`base_dim=54`, `1.23M` + `DomainRand`) fue diseñado explícitamente tras inspeccionar las brechas en `test` contra MedViTV2-L (`derma`, `organa`, `organc`, `path`, `retina`, `oct`). Protocolo externo **pre-registrado** en `docs/EXTERNAL_VALIDATION_PROTOCOL.md` (Tier 1: **BUS-BRA**, Zenodo `10.5281/zenodo.8231412`, CC-BY-4.0, 1,875 ecografías de mama, 1,064 pacientes, 0% solape con BUSI) antes de ejecutar en L4. | Declarar el sobreajuste adaptativo en Amenazas a la Validez (C6) y reportar evaluación congelada en BUS-BRA. |
| **H7. Robustez OOD circular** | **CONFIRMADA (3/4 vistas en entrenamiento); CORRUPCIONES NO VISTAS PENDIENTES L4** | `multigrid_data.py:226-247` entrena `DomainRand` con gamma, afinidad+mezcla de tinción y ruido gaussiano; `superpaper_suite.py:103-129` evalúa esas **mismas 3 familias** + solo 1 no vista (`optical_blur`). Al separar el reporte existente: en las **3 vistas**, la caída baja `3.46×` (`0.0097 -> 0.0028`), pero en la **única no vista (`optical_blur`)** la mejora se colapsa a solo **`1.36×` vs v5 (`0.0038 -> 0.0028`) y `1.18×` vs ConvNeXt (`0.0033 -> 0.0028`)**, e incluso **empeora en `octmnist`** (`0.0124` vs `0.0098`). Script listo para 7 corrupciones no vistas en L4 + investigación `MedMNIST-C` (`arXiv:2406.17536`). | Retirar la afirmación general de "2.93× menor caída OOD", separar siempre "vistas" vs "no vistas" y reportar corrupciones no vistas / MedMNIST-C (C6). |
| **H8. Few-shot con 1 semilla y 1 subconjunto** | **CONFIRMADA (código) / REPLICACIÓN 5×3 PENDIENTE L4** | Confirmado en `superpaper_suite.py:365-383`: usó exactamente 1 subconjunto (`seed=42`), 1 semilla (`seed=42`) y un único `lr` fijo sin búsqueda emparejada. Además `superpaper_suite.py:323` no usa `GradScaler`. Script `run_phase_a_gpu.py --only h8_fewshot` listo para 5 subconjuntos × 3 semillas (=15 corridas/punto) con búsqueda de `lr` idéntica en `val` para ambas arquitecturas. | Reemplazar la Tabla Few-Shot del paper por media ± desviación de 5×3 corridas con tuning emparejado. |
| **H9. INT8 "93.75% Top-1"** | **CONFIRMADA (muestras sintéticas de ruido!); TEST COMPLETO 12/12 PENDIENTE L4** | Hallazgo crítico en `export_edge_onnx.py:309-330`: el `93.75%` (`15/16`) se midió sobre **16 tensores aleatorios uniformes `rng.uniform(-1, 1)`** (NO imágenes clínicas reales de BloodMNIST test), y la calibración QDQ (líneas 278–282) también usó 24 tensores de ruido aleatorio. Script `run_phase_a_fast.py --only h9_int8` listo para evaluar FP32 e INT8 en el **100% del test oficial de los 12 datasets**. | Retirar la cifra `93.75%` basada en ruido sintético; reportar `ΔAUC` y Top-1 reales sobre el test completo de los 12 datasets (C5). |
| **H10. Lean 4, axiomas y contracción** | **PARCIALMENTE REFUTADA (hipótesis no impuesta + desajustes texto/código); `lake build` Linux PENDIENTE L4** | (1) Conteo real en `formal_lean/ZenithMath/*.lean`: **`171` teoremas públicos + `9` privados = `180` totales**, `0 sorry`, `0` axiomas propios; la cifra "66 teoremas" corresponde exactamente a los **`66` `#print axioms`** listados en `Verification.lean`. (2) **Hallazgo clave en `looped_v5.py:96-100`:** `FrontierV5Looped.lean:124` exige como hipótesis `hf_lip` (`f` 1-Lipschitz), pero `self.cell` en Python **NO impone norma espectral ni restricción 1-Lipschitz** (solo acota magnitud con `B*tanh(z/B)`, y `h_0` tampoco está acotado a `B`), por lo que la contracción de Banach **NO está garantizada por construcción** en la red entrenada, solo se observa empíricamente. (3) Discrepancias menores texto vs código: Paper Eq.(1)/Thm 4.1 omite el ancla `x_0`; Paper Prop 4.2 dice `p<=298000 => 546x` pero Lean prueba `p<=300000 => 543x`; Paper §3.1 menciona canales de coordenadas `(u,v)` inexistentes en `MultigridContinuousStem`. (4) `lake.exe` local fue bloqueado por Windows App Control (`os error 4551`); `run_phase_a_fast.py --only h10_lean` correrá `lake clean && lake build` en Colab Linux. | Corregir Eq.(1), Thm 4.1, Prop 4.2 y §3.1; explicitar que Lean certifica invariantes algebraicos abstractos bajo hipótesis (no pesos entrenados, no redondeo BF16/FP16 ni exactitud clínica) y que la 1-Lipschitzianidad no se impone por construcción. |
| **H11. Fugas y duplicados de imágenes** | **PARCIALMENTE VERIFICADA (OrganA/C/S confirmado); HASHES 12/12 PENDIENTE L4** | Confirmado en fuente primaria (`arXiv:2110.14795`, p. 5): `OrganA`, `OrganC` y `OrganS` comparten exactamente la misma partición por paciente/volumen CT de LiTS (`115` train / `16` val / `70` test scans). Auditoría de hashes SHA-256 + dHash 64-bit intra-dataset y entre los 12 datasets lista en `run_phase_a_fast.py --only h11_leakage`. | Documentar cualquier duplicado exacto o casi-duplicado detectado en los splits oficiales de MedMNIST+. |

---
## Detalle H1 — Sesgo de Selección en Campeones (12 Datasets × 3 Familias)

### 1.1 Selección de campeón entre las 3 familias (Test vs. Regla C1 estrictamente por `val`)
| Dataset | Elegido por Test (Notebook actual) | Test AUC | Elegido por Val (Regla C1) | Test AUC (C1) | Test Raw (C1) | Optimismo (Test − C1) | ¿Cambia Familia? |
|---|---|---:|---|---:|---:|---:|:---:|
| `bloodmnist` | `zenith_v5_297k` s42 | 0.9995 | `zenith_v5_297k` s42 | 0.9995 | 0.9994 | +0.0000 | No |
| `dermamnist` | `zenith_v55_1m2_dr` s42 | 0.9557 | `zenith_v55_1m2_dr` s43 | 0.9554 | 0.9508 | +0.0003 | No |
| `retinamnist` | `zenith_v55_1m2_dr` s43 | 0.8102 | `zenith_v5_297k` s44 | 0.7718 | 0.7718 | +0.0384 | **SÍ** |
| `pneumoniamnist` | `zenith_v55_1m2_dr` s43 | 0.9898 | `zenith_v55_1m2_dr` s43 | 0.9898 | 0.9888 | +0.0000 | No |
| `breastmnist` | `convnext_mf_251k` s43 | 0.9084 | `zenith_v55_1m2_dr` s44 | 0.8977 | 0.8766 | +0.0107 | **SÍ** |
| `organamnist` | `convnext_mf_251k` s44 | 0.9986 | `zenith_v5_297k` s42 | 0.9969 | 0.9969 | +0.0017 | **SÍ** |
| `organcmnist` | `convnext_mf_251k` s42 | 0.9968 | `zenith_v5_297k` s42 | 0.9959 | 0.9959 | +0.0009 | **SÍ** |
| `organsmnist` | `zenith_v55_1m2_dr` s42 | 0.9789 | `convnext_mf_251k` s42 | 0.9783 | 0.9782 | +0.0006 | **SÍ** |
| `pathmnist` | `zenith_v55_1m2_dr` s42 | 0.9960 | `zenith_v5_297k` s42 | 0.9915 | 0.9882 | +0.0045 | **SÍ** |
| `octmnist` | `zenith_v5_297k` s44 | 0.9894 | `zenith_v55_1m2_dr` s42 | 0.9889 | 0.9898 | +0.0005 | **SÍ** |
| `chestmnist` | `zenith_v55_1m2_dr` s42 | 0.8065 | `zenith_v55_1m2_dr` s44 | 0.8065 | 0.8021 | +0.0000 | No |
| `tissuemnist` | `convnext_mf_251k` s42 | 0.9407 | `convnext_mf_251k` s42 | 0.9407 | 0.9362 | +0.0000 | No |

- **Resumen cruce entre familias:** La familia ganadora cambia en **7/12** datasets; optimismo medio = **`+0.0048`**, máximo = **`+0.0384`** (`retinamnist`).

### 1.2 Tabla completa 12 × 3 = 36 pares `(dataset, familia)`: Semilla por Val vs. Semilla por Test
| Dataset | Familia | Seeds | Semilla Val | Val AUC | Test TTA (Val) | Semilla Test | Test TTA (Test) | Optimismo TTA | Optimismo Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bloodmnist` | `zenith_v5_297k` | 3 | s42 | 0.9999 | 0.9995 | s42 | 0.9995 | +0.0000 | +0.0000 |
| `bloodmnist` | `convnext_mf_251k` | 3 | s42 | 0.9999 | 0.9994 | s43 | 0.9995 | +0.0001 | +0.0000 |
| `bloodmnist` | `zenith_v55_1m2_dr` | 3 | s42 | 0.9999 | 0.9992 | s44 | 0.9994 | +0.0002 | +0.0002 |
| `dermamnist` | `zenith_v5_297k` | 3 | s43 | 0.9535 | 0.9400 | s44 | 0.9461 | +0.0061 | +0.0012 |
| `dermamnist` | `convnext_mf_251k` | 3 | s42 | 0.9598 | 0.9509 | s44 | 0.9528 | +0.0019 | +0.0012 |
| `dermamnist` | `zenith_v55_1m2_dr` | 3 | s43 | 0.9622 | 0.9554 | s42 | 0.9557 | +0.0003 | +0.0007 |
| `retinamnist` | `zenith_v5_297k` | 3 | s44 | 0.8483 | 0.7718 | s43 | 0.7788 | +0.0070 | +0.0070 |
| `retinamnist` | `convnext_mf_251k` | 3 | s44 | 0.8273 | 0.7401 | s43 | 0.7518 | +0.0117 | +0.0116 |
| `retinamnist` | `zenith_v55_1m2_dr` | 3 | s43 | 0.8406 | 0.8102 | s43 | 0.8102 | +0.0000 | +0.0000 |
| `pneumoniamnist` | `zenith_v5_297k` | 3 | s44 | 0.9979 | 0.9791 | s42 | 0.9843 | +0.0052 | +0.0052 |
| `pneumoniamnist` | `convnext_mf_251k` | 3 | s44 | 0.9978 | 0.9871 | s44 | 0.9871 | +0.0000 | +0.0000 |
| `pneumoniamnist` | `zenith_v55_1m2_dr` | 3 | s43 | 0.9991 | 0.9898 | s43 | 0.9898 | +0.0000 | +0.0000 |
| `breastmnist` | `zenith_v5_297k` | 3 | s43 | 0.9407 | 0.9058 | s43 | 0.9058 | +0.0000 | +0.0000 |
| `breastmnist` | `convnext_mf_251k` | 3 | s44 | 0.9825 | 0.9025 | s43 | 0.9084 | +0.0059 | +0.0059 |
| `breastmnist` | `zenith_v55_1m2_dr` | 3 | s44 | 0.9741 | 0.8977 | s43 | 0.9050 | +0.0073 | +0.0074 |
| `organamnist` | `zenith_v5_297k` | 3 | s42 | 1.0000 | 0.9969 | s43 | 0.9970 | +0.0001 | +0.0001 |
| `organamnist` | `convnext_mf_251k` | 3 | s42 | 1.0000 | 0.9983 | s44 | 0.9986 | +0.0003 | -0.0001 |
| `organamnist` | `zenith_v55_1m2_dr` | 3 | s42 | 1.0000 | 0.9978 | s42 | 0.9978 | +0.0000 | +0.0000 |
| `organcmnist` | `zenith_v5_297k` | 3 | s42 | 1.0000 | 0.9959 | s42 | 0.9959 | +0.0000 | +0.0000 |
| `organcmnist` | `convnext_mf_251k` | 3 | s42 | 1.0000 | 0.9968 | s42 | 0.9968 | +0.0000 | +0.0000 |
| `organcmnist` | `zenith_v55_1m2_dr` | 3 | s42 | 1.0000 | 0.9961 | s42 | 0.9961 | +0.0000 | +0.0000 |
| `organsmnist` | `zenith_v5_297k` | 3 | s42 | 0.9949 | 0.9775 | s43 | 0.9781 | +0.0006 | +0.0001 |
| `organsmnist` | `convnext_mf_251k` | 3 | s42 | 0.9952 | 0.9783 | s43 | 0.9785 | +0.0002 | +0.0003 |
| `organsmnist` | `zenith_v55_1m2_dr` | 3 | s42 | 0.9952 | 0.9789 | s42 | 0.9789 | +0.0000 | +0.0000 |
| `pathmnist` | `zenith_v5_297k` | 3 | s42 | 0.9998 | 0.9915 | s43 | 0.9953 | +0.0038 | +0.0051 |
| `pathmnist` | `convnext_mf_251k` | 3 | s42 | 0.9998 | 0.9951 | s42 | 0.9951 | +0.0000 | +0.0000 |
| `pathmnist` | `zenith_v55_1m2_dr` | 1 | s42 | 0.9997 | 0.9960 | s42 | 0.9960 | +0.0000 | +0.0000 |
| `octmnist` | `zenith_v5_297k` | 3 | s43 | 0.9949 | 0.9863 | s44 | 0.9894 | +0.0031 | +0.0049 |
| `octmnist` | `convnext_mf_251k` | 3 | s42 | 0.9953 | 0.9840 | s44 | 0.9857 | +0.0017 | +0.0018 |
| `octmnist` | `zenith_v55_1m2_dr` | 1 | s42 | 0.9961 | 0.9889 | s42 | 0.9889 | +0.0000 | +0.0000 |
| `chestmnist` | `zenith_v5_297k` | 3 | s42 | 0.7832 | 0.7831 | s42 | 0.7831 | +0.0000 | +0.0000 |
| `chestmnist` | `convnext_mf_251k` | 3 | s44 | 0.7935 | 0.7895 | s42 | 0.7897 | +0.0002 | -0.0005 |
| `chestmnist` | `zenith_v55_1m2_dr` | 3 | s44 | 0.8030 | 0.8065 | s42 | 0.8065 | +0.0000 | -0.0016 |
| `tissuemnist` | `zenith_v5_297k` | 3 | s43 | 0.9283 | 0.9300 | s43 | 0.9300 | +0.0000 | +0.0000 |
| `tissuemnist` | `convnext_mf_251k` | 3 | s42 | 0.9398 | 0.9407 | s42 | 0.9407 | +0.0000 | +0.0000 |
| `tissuemnist` | `zenith_v55_1m2_dr` | 1 | s42 | 0.9333 | 0.9345 | s42 | 0.9345 | +0.0000 | +0.0000 |

---
## Detalle H3 — Correlación de Spearman (`best_val_auc` vs `test_tta_auc`)
- **Agrupada global (`N=102` corridas):** `rho = 0.9409` (`p = 7.98e-49`), artefacto de mezclar tareas de distinta dificultad.
- **Intra-dataset (10 datasets con `val` no constante):** media `rho = 0.3515`, mediana `rho = 0.4657`.
- **Concordancia de pares de semillas dentro de la misma familia:** `31/57 (54.4%)`.

| Dataset | N corridas | Spearman `rho` (Val vs Test TTA) | p-valor | Spearman `rho` (Val vs Test Raw) | Observación |
|---|---:|---:|---:|---:|---|
| `bloodmnist` | 9 | -0.4009 | 0.2849 | -0.2857 | Negativa |
| `dermamnist` | 9 | +0.8667 | 0.0025 | +0.8167 | Significativa p<0.05 |
| `retinamnist` | 9 | +0.5167 | 0.1544 | +0.5000 | No significativa |
| `pneumoniamnist` | 9 | +0.6360 | 0.0656 | +0.6500 | No significativa |
| `breastmnist` | 9 | +0.2395 | 0.5348 | +0.2259 | No significativa |
| `organamnist` | 9 | N/D | N/D | N/D | Val AUC constante (=1.0000 en todas las corridas) |
| `organcmnist` | 9 | N/D | N/D | N/D | Val AUC constante (=1.0000 en todas las corridas) |
| `organsmnist` | 9 | +0.4146 | 0.2672 | +0.3426 | No significativa |
| `pathmnist` | 7 | -0.6124 | 0.1438 | -0.6124 | Negativa |
| `octmnist` | 7 | -0.0909 | 0.8463 | +0.4001 | Negativa |
| `chestmnist` | 9 | +0.9456 | 0.0001 | +0.9707 | Significativa p<0.05 |
| `tissuemnist` | 7 | +1.0000 | 0.0000 | +0.9286 | Significativa p<0.05 |

---
## Detalle H5 — Verificación Primaria de Protocolos y Referencias

### 5.1 Auditoría de fuentes primarias
1. **MedMNIST v2** (Yang et al., `arXiv:2110.14795`, *Scientific Data* 2023, URL: `https://arxiv.org/pdf/2110.14795.pdf`, p. 6 §*Baseline Methods* & p. 8 Tabla 3):  
   > *"the input resolutions are 28 or **224 (resized from 28)** for the ResNet-18 and ResNet-50."*  
   Media de ≥3 corridas, modelo único, sin TTA ni ensamble. Comparar nuestros modelos en **224 nativo** contra `ResNet-50 (224)` de MedMNIST v2 es una comparación desalineada en resolución.
2. **MedViTV2** (Manzari et al., `arXiv:2502.13693`, URL: `https://arxiv.org/pdf/2502.13693.pdf`, pp. 12–14 §4.2 & Tabla 5):  
   Entrenamiento por dataset separado, 100 épocas, batch 128, AdamW `lr=1e-3`, imágenes redimensionadas a `224×224` siguiendo las configuraciones de MedMNIST v2 (`28→224`), modelo único, sin TTA ni ensamble, AUC redondeada a 3 decimales. **Las 12 ACC de MedViTV2-L en `multigrid_data.py` y Tabla 2 del paper no coinciden con la Tabla 5 (p. 14) de `arXiv:2502.13693`** (ej. BloodMNIST ACC real `98.7%` vs `98.5%` citado; PathMNIST `97.7%` vs `96.4%`; OCTMNIST `95.2%` vs `91.5%`; OrganAMNIST `97.3%` vs `95.8%/96.2%`).
3. **MedMNIST+** (Doerrich et al., `arXiv:2404.15786v3`, *Scientific Reports* 2025, URL: `https://arxiv.org/pdf/2404.15786.pdf`, p. 6 Tabla 2 & pp. 19–30 Tablas Suplementarias S1–S12):  
   Comparador justo en **resolución nativa `224×224`**, 3 semillas independientes, modelo único sin TTA ni ensamble (preentrenado en ImageNet):
   - **ResNet-18 (11.2M, nativo 224):** media 12 datasets = **`0.9451 ± 0.0024`**
   - **DenseNet-121 (8.0M, nativo 224):** media 12 datasets = **`0.9503 ± 0.0023`**
   - **VGG16 (138.4M, nativo 224):** media 12 datasets = **`0.9530 ± 0.0022`**
   - **ViT-B/16 (86.6M, nativo 224):** media 12 datasets = **`0.9408 ± 0.0038`**
   - **Best-of-Doerrich (nativo 224):** media 12 datasets = **`0.9599`**

### 5.2 Comparación justa sin TTA (`test_raw_auc`) de nuestras 3 familias
| Familia | Params | Media 12-DS `RAW` (sin TTA) | Media 12-DS `TTA` | Wins `RAW` vs Doerrich R18 (224 nativo) | Wins `RAW` vs Doerrich DN121 (224 nativo) | Wins `RAW` vs MedViTV2-L (28→224) |
|---|---:|---:|---:|---:|---:|---:|
| `Zenith v5` | 297K | **0.9337** | 0.9355 | 2/12 | 1/12 | 1/12 |
| `ConvNeXt-MF` | 251K | **0.9378** | 0.9392 | 7/12 | 3/12 | 1/12 |
| `Zenith v5.5 (+DR)` | 1.23M | **0.9425** | 0.9454 | 6/12 | 1/12 | 3/12 |

---
## Detalle H6 — Reconstrucción de Sobreajuste Adaptativo (`git log` + ADR-005)
Decisiones documentadas tomadas **después** de observar las brechas en el split `test` de `Zenith v5 (<298K)` contra MedViTV2-L:
1. **Diseño de `Zenith v5.5` (`base_dim=54`, `1.23M`) y `DomainRand`** (ADR-005, `2026-12-11`, commit `2f6b78b`, y `paper/latex/zenith_medfound_paper_en.tex:185`): amplió el presupuesto de `<298K` a `1.23M` e introdujo gamma/tinción/ruido específicamente tras ver pérdidas de `0.0015–0.011` en el `test` oficial de `derma`, `organa`, `organc`, `retina`, `path` y `oct`.
2. **Selección de lista de campeones para la web/Colab** (commit `32c74d5`, `notebooks/train_phase2_champions_colab.ipynb`): seleccionó la arquitectura y semilla de mayor `test_tta_auc` por dataset.
3. **Validación externa pre-registrada (sin sesgo adaptativo):** protocolo congelado en `docs/EXTERNAL_VALIDATION_PROTOCOL.md` (BUS-BRA CC-BY-4.0, 1,875 ecografías de mama independientes de BUSI; PAD-UFES-20 CC-BY-4.0 como Tier 2), listo para ejecutarse con modelos congelados en L4.

---
## Detalle H7 — Separación OOD: Corrupciones Vistas vs. No Vistas
| Modelo Congelado | Clean AUC | Clean ECE ↓ | Caída en 3 VISTAS (`gamma`, `stain`, `noise`) ↓ | Caída en 1 NO VISTA (`optical_blur`) ↓ |
|---|---:|---:|---:|---:|
| `zenith_medfound_v5_noDR` | 0.9744 | 0.0868 | `0.0097` | `0.0038` |
| `convnext_medfound_noDR` | 0.9742 | 0.0676 | `0.0067` | `0.0033` |
| `zenith_medfound_v55_DomainRand` | 0.9783 | 0.0765 | `0.0028` | `0.0028` |

- **Benchmark estándar investigado:** **MedMNIST-C** (Di Salvo et al., `arXiv:2406.17536`, `https://github.com/francescodisalvo05/medmnistc-api`, paquete `medmnistc`), que define 5 severidades en 5 categorías (Digital, Noise, Blur, Color, Task-Specific) sobre los 12 test sets de MedMNIST+.
- **Experimento L4 en cola (`run_phase_a_fast.py --only h7_ood`):** añade 6 corrupciones genuinamente no vistas (`motion_blur`, `jpeg_q20`, `pixelation_4x`, `contrast_down`, `salt_pepper`, `vignette_dark`) además de `optical_blur`.

---
## Detalle H10 — Conciliación Lean 4, Contracción y Alcance Real

### 10.1 Conteo exacto de declaraciones (`formal_lean/ZenithMath/*.lean`)
| Archivo `.lean` | Teoremas públicos | Teoremas privados | `#print axioms` | `sorry` en código |
|---|---:|---:|---:|---:|
| `Activations.lean` | 16 | 0 | 0 | 0 |
| `FrontierPrimitives.lean` | 14 | 4 | 0 | 0 |
| `FrontierV4.lean` | 11 | 0 | 0 | 0 |
| `FrontierV5Looped.lean` | 7 | 3 | 0 | 0 |
| `FrontierV5Multigrid.lean` | 9 | 0 | 0 | 0 |
| `MetaArchitecture.lean` | 17 | 0 | 0 | 0 |
| `OmniAndKAN.lean` | 12 | 0 | 0 | 0 |
| `OrderedField.lean` | 81 | 0 | 0 | 0 |
| `RatModel.lean` | 4 | 2 | 0 | 0 |
| `Verification.lean` | 0 | 0 | 66 | 0 |
| **TOTAL** | **171** | **9** | **66** | **0** |

### 10.2 Tabla Teorema (citado en paper) → Código Python y Verificación de Hipótesis
| Teorema Lean 4 | Función / Módulo Python | ¿Hipótesis impuesta por construcción? | Nota de rigor |
|---|---|---|---|
| `looped_trajectory_bounded_all_K` | `LoopedFrontierStage.step_update` (`zenith_core/frontier/looped_v5.py:86-100`) | **Parcial** | `bound_scale * tanh(raw / bound_scale)` impone `|F_k| <= M`, pero `h_0` inicial no está acotado explícitamente a `[-M, M]`. |
| `looped_banach_contraction_step`, `looped_banach_geometric_decay` | `LoopedFrontierStage.step_update` (`zenith_core/frontier/looped_v5.py:86-100`) | **NO** | Lean asume `hf_lip` (`f` 1-Lipschitz). `self.cell` (`FrontierCell`) no aplica spectral norm ni restricción de Lipschitz; la contracción solo se observa empíricamente. Además Paper Eq.(1)/Thm 4.1 omiten el término ancla `beta*x_0`. |
| `deep_supervision_convex_bound` | `deep_supervision_soft_loss` (`pretrain_medfound.py`) | **Sí** | Pesos positivos normalizados garantizan combinación convexa de pérdidas por loop. |
| `multigrid_laplacian_hf_bound` | `MultigridContinuousStem.forward` (`multigrid_v5.py:145-146`) | **Sí (sobre entrada acotada)** | `x - avg_pool2d(x, 3, 1, 1)` satisface `|x - m| <= 2M` sobre entrada acotada. |
| `multigrid_film_scale_bound` | `MultigridContinuousStem.forward` (`multigrid_v5.py:162-166`) | **Sí** | `0.5 * tanh(scale_mlp(s))` impone `|gamma|, |beta| < 0.5`. Nota: Paper §3.1 cita canales `(u, v)` inexistentes en código. |
| `multigrid_domain_rand_affine_bound`, `multigrid_stain_convex_mix_bound` | `augment_medical_gpu` (`multigrid_data.py:226-247`) | **Sí** | Ganancias, sesgos y mezcla convexa acotados; salida clamped a `[-1.5, 1.5]`. |
| `d4_group_presentation`, `tropical_dilation_lipschitz_one`, `clifford2_rotor_grade_isometry`, `kuramoto_tangent_orthogonal`, `anisotropic_pde_max_principle`, `pade_denom_ge_one`, `fast_weight_delta_unit_key_contraction` | `zenith_core/frontier/primitives.py` | **Exacto en modelo algebraico abstracto** | Certifica las fórmulas matemáticas sobre `OrderedField`; la implementación usa float32/BF16 en GPU/ONNX. |
| `multigrid_compression_vs_medvitv2l`, `multigrid_v55_compression_vs_medvitv2l` | Constantes en `FrontierV5Multigrid.lean:161-169` | **Aritmética `Nat` (desajuste menor con paper)** | Lean prueba `p <= 300,000 => 543*p <= 162,900,000` (el paper cita `298,000 / 546x`). |

### 10.3 Qué NO está probado en Lean 4 (declaración explícita)
- **Pesos entrenados ni convergencia de SGD/AdamW.**
- **Propiedad 1-Lipschitz de `FrontierCell` con pesos entrenados** (por ende la contracción de Banach es empírica, no certificada para la red entrenada).
- **Aritmética de punto flotante (FP32 / BF16 / FP16 / INT8), kernels Triton ni compilación ONNX.**
- **Exactitud diagnóstica, AUC, calibración clínica, generalización OOD ni seguridad regulatoria clínica.**

---
## Plan de Ejecución Inmediata en tu Colab L4 (Sin Perder la GPU)
Una vez apruebes el `git diff` y autorices el `push` (Regla 6), ejecutamos en tu misma pestaña de Colab L4:
1. **Bloque Rápido (~15–20 min):** `python scripts/rigor_audit/run_phase_a_fast.py --only all` → completa **H10** (`lake build` Linux + `#print axioms`), **H11** (hashes 12/12), **H7** (7 corrupciones no vistas), **H6** (validación externa congelada BUS-BRA) y **H9** (FP32 vs INT8 en el 100% del test de los 12 datasets).
2. **Bloque GPU (~2–4 h escalonado con guardado incremental):** `python scripts/rigor_audit/run_phase_a_gpu.py --only h2_variance,h4_probs_ci,h3_cv5,h8_fewshot` → completa **H2** (5× misma semilla nondet vs determinista), **H4** (`_test_probs.npz` + bootstrap 95% IC + DeLong pareado), **H3** (CV-5 sobre `train+val`) y **H8** (few-shot 5×3 con tuning emparejado).
