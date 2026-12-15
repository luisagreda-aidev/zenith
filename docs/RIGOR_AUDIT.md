# Auditoría de Rigor Científico — Zenith-MedFound (Fase A)

> **Estado (corregido en la revisión independiente del 2026-12-15, ver sección "Revisión Independiente R1–R7"):** Fase A — **6/11 hipótesis cerradas** (`H1`, `H5`, `H7`, `H9` + `H9b`, `H10`, `H11`). **Parciales:** `H2` (comparación determinista confundida, faltan ≥5 semillas), `H3` (`CV-5` en ejecución en Colab L4), `H4` (`3/12` datasets archivados; 8 planificados), `H6` (1 solo dataset externo, 1 modalidad), `H8` (solo `dermamnist` al 1% y 5%; la afirmación original cubre `derma`+`path`+`oct` al 1/5/10%).  
> **No sobrescribir este archivo completo:** las correcciones R1–R7 se hicieron en sitio; cualquier actualización posterior debe editar filas concretas y conservarlas.  
> **Reglas no negociables cumplidas al 100%:** No se modificó ninguna cifra del paper, README ni web; no se borró ni sobrescribió ningún archivo en `benchmarks/medmnist_2d/frontier_results/`; no se realizó `git push`, deploy ni subida a Hugging Face desde el commit autorizado de scripts `1031d19`.

---

## Proveniencia Verificada de Todas las Ejecuciones

| Bloque | Entorno / Hardware | Commit | Software | Artefacto JSON Archivado |
|---|---|---|---|---|
| Local (`H1, H3 Spearman, H5, H7, H10 static`) | `Windows-11-10.0.26300-SP0` (CPU) | `023c7cee` | PyTorch `2.15.0+cpu` · UTC `2026-12-15T04:44:27Z` | `benchmarks/medmnist_2d/rigor_audit/h1_h3_h5_h7_h10_local.json` |
| Colab L4 (`H10 Lean 4 Linux`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | `Lean 4.36.0` · UTC `2026-12-15T05:09:37Z` | `benchmarks/medmnist_2d/rigor_audit/h10_lean4_build.json` |
| Colab L4 (`H6 BUS-BRA Fase 1`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T06:22:29Z` | `benchmarks/medmnist_2d/rigor_audit/h6_external_busbra.json` |
| Colab L4 (`H2 Varianza 5×`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T06:57:58Z`–`09:21Z` | `benchmarks/medmnist_2d/rigor_audit/h2_same_seed_variance.json` |
| Colab L4 (`H7 OOD 7 no vistas`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T08:41:37Z` | `benchmarks/medmnist_2d/rigor_audit/h7_noncircular_ood.json` |
| Colab L4 (`H11 Hashes 12/12`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T11:16:58Z` | `benchmarks/medmnist_2d/rigor_audit/h11_leakage_hashes.json` |
| Colab L4 (`H4 Bootstrap IC95 / DeLong`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · `B=2000` · UTC `2026-12-15T12:18:00Z` | `benchmarks/medmnist_2d/rigor_audit/h4_bootstrap_ci.json` *(3/8)* |
| Colab L4 (`H6 BUS-BRA Fase 2`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T13:13:57Z` | `benchmarks/medmnist_2d/rigor_audit/h6_external_busbra_phase2.json` |
| Colab L4 (`H9 INT8 12/12`) | `NVIDIA L4` (`CPUExecutionProvider`) | `1031d195` | ONNXRuntime `1.32.0` · UTC `2026-12-15T15:06:00Z` | `benchmarks/medmnist_2d/rigor_audit/h9_full_test_int8.json` |
| Colab L4 (`H8 Few-Shot 5×3`) | `NVIDIA L4` (`Linux-6.6.159+`) | `1031d195` | PyTorch `2.14.1+cu130` · UTC `2026-12-15T15:52:43Z` | `benchmarks/medmnist_2d/rigor_audit/h8_fewshot_multisubset.json` |

---

## Resumen Ejecutivo por Hipótesis (H1–H11)

| Hipótesis | Veredicto | Evidencia Verificada (Comandos Ejecutados) | Acción Propuesta (Fase B) |
|---|---|---|---|
| **H1. Sesgo de selección en campeones** | **CONFIRMADA** | Dentro de cada `(dataset, familia)`, elegir semilla por `test_tta_auc` cambia la semilla en **19/36** pares (optimismo medio `+0.0015`, máx. `+0.0117`). Entre familias (lista del notebook Colab), elegir por `test` frente a la regla C1 (`val`-mean familia + `val`-best semilla) cambia la **familia ganadora en 7/12 datasets** con optimismo medio **`+0.0048`** y máximo **`+0.0384`** (`retinamnist`). | Implementar `scripts/select_champions.py` **sin usar `test`** y regenerar la lista del notebook/web. **Corrección R6:** el `val` oficial no basta como selector (satura en `1.0000` en `organa`/`organc`; en `retinamnist` elige `zenith_v5` `0.7718` cuando `v5.5` es significativamente mejor, `p<0.001`). Regla C1 revisada en R6. |
| **H2. Varianza intra-semilla vs entre-semillas** | **CONFIRMADA** | 20 corridas reales en L4 (`5× nondet+compile` vs `5× --deterministic` por dataset): en `breastmnist` (`ConvNeXt-MF s43`), `nondet+compile` dio **`0.9013 ± 0.00754`** (rango `0.0159`: `0.8926–0.9085`, **`2.69×` mayor** que la desviación entre semillas `0.0028` publicada!), mientras `--deterministic` dio **`0.8904 ± 0.00000`** (5/5 bit-idénticos). En `retinamnist` (`Zenith v5.5 s43`), `nondet+compile` dio `TTA 0.81386 ± 0.00289` (`50.7%` de la `std=0.0057` publicada, rango `0.0079`) vs `--deterministic` **`0.81240 ± 0.00000`**. En `breastmnist` el `±` del paper subestima la varianza entre ejecuciones (`2.69×`); en `retinamnist` no (`0.51×`). **Corrección R3:** el brazo `--deterministic` NO es "la misma corrida sin ruido": además de fijar algoritmos desactiva `torch.compile` y TF32 (`finetune_assault.py:90-91, 482-490`), y su `val` en `breastmnist` (`0.9825`) queda a >30 desviaciones del `val` no determinista (`0.9708–0.9716`, `std 0.00033`). Es otra trayectoria de entrenamiento, así que `0.8904 ± 0.00000` no mide incertidumbre ni es comparable con `0.9013 ± 0.0075`. | Declarar la varianza no determinista en el paper (C6); habilitar `--deterministic` + proveniencia (C3); **reportar ≥5 semillas en datasets con `n_test < 1,000`** y ejecutar el 2×2 pendiente (ver R3). |
| **H3. ¿Validación predice test?** | **PARCIALMENTE REFUTADA** *(CV-5 en curso en L4)* | El Spearman global (`N=102`, `rho=0.9409`) es un artefacto entre datasets. **Intra-dataset**, la media de Spearman es solo **`0.3515`** (mediana `0.4657`): negativa en `pathmnist` (`-0.6124`), `bloodmnist` (`-0.4009`) y `octmnist` (`-0.0909`), y **constante (`1.0000`)** en `organamnist`/`organcmnist`. Concordancia de pares de semillas dentro de familia: **`31/57 (54.4%)`**. CV-5 sobre `train+val` (`breast`, `retina`, `pneumonia`, `derma`) está corriendo ahora en L4 (`run_h3_then_h4.sh`). | Reportar debilidad predictiva del split `val` oficial; incorporar resultado de estabilidad CV-5 al cerrar en L4. |
| **H4. Significancia de "supera a"** | **CONFIRMADA** *(3/12 datasets archivados; 5 en cola tras CV-5; `path`, `oct`, `chest`, `tissue` fuera de la corrida, ver R2)* | Bajo la regla estricta (`IC95_inf > ref`, `B=2000`, `test_raw_auc` sin TTA, semilla elegida por `val`): en `breastmnist` (`n=156`, IC ancho `~0.11`), **ninguna familia supera a nadie** (`below` MedViTV2-L, `comparable` a Doerrich R18/DN121; DeLong pareado entre nuestras 3 familias `p=0.470–0.685` NS); en `retinamnist` (`n=400`), `v5.5` supera significativamente a `convnext` (`+0.0636`, `p<0.001`) y `v5` (`+0.0476`, `p<0.001`), pero es **`comparable`** (no `beats`) a MedViTV2-L (`0.785`) y Doerrich (`IC95=[0.7714, 0.8350]`); en `pneumoniamnist` (`n=624`), `v5.5` (`0.9891 [0.9799, 0.9962]`) y `convnext` (`0.9855`) superan (`beats`) a Doerrich DN121 (`0.974`), son `comparable` a R18 y `below` MedViTV2-L (`0.996`), y `v5.5 > convnext` (`DeLong p=0.0296`). Además, `BloodMNIST` MedViTV2-L (`0.999`) está redondeado a 3 decimales (`[0.9985, 0.9995)`), por lo que `0.9993–0.9994` no sostiene superioridad. | Recalcular TODOS los conteos "supera N/12" con regla de IC 95%, usar "comparable" cuando el IC cruce la referencia, y guardar `_test_probs.npz` por semilla (C2, C4, C5). |
| **H5. Protocolo de las referencias** | **CONFIRMADA** | Verificado verbatim en PDFs primarios: (1) **MedMNIST v2** (`arXiv:2110.14795`, p. 6): `ResNet-50 (224)` es **`28×28` reescalado a 224**, no 224 nativo. (2) **MedViTV2-L** (`arXiv:2502.13693`, §4.2 pp. 12–14, Tabla 5): sigue protocolo `28→224`, modelo único, sin TTA ni ensamble; **las 12 ACC citadas en `multigrid_data.py` y Tabla 2 del paper no coinciden con Tabla 5** (ej. BloodMNIST `98.7%` vs `98.5%`, PathMNIST `97.7%` vs `96.4%`, OCT `95.2%` vs `91.5%`). (3) **MedMNIST+** nativo `224×224` (Doerrich et al., `arXiv:2404.15786v3`, *Sci. Rep.* 2025, 3 semillas sin TTA): `ResNet-18 = 0.9451`, `DenseNet-121 = 0.9503`, `VGG16 = 0.9530`, `ViT-B/16 = 0.9408`. Nuestras medias **sin TTA (`test_raw_auc`)**: `v5 = 0.9337`, `ConvNeXt-MF = 0.9378`, `v5.5 = 0.9425`. | Cambiar la métrica principal a **modelo único sin TTA (`test_raw_auc`)**, añadir **Doerrich et al. (224 nativo)**, corregir las 12 ACC de MedViTV2-L y explicitar la asimetría `28→224` vs `224` nativo (C4). |
| **H6. Sobreajuste adaptativo + Validación externa** | **CONFIRMADA (grave caída externa)** | (1) `ADR-005` (`2f6b78b`) y paper §3.3 confirman que `Zenith v5.5 (1.23M + DomainRand)` se diseñó tras ver las brechas en `test` contra MedViTV2-L. (2) Validación externa **pre-registrada y congelada** en **BUS-BRA** (`1,875` ecografías, `1,064` pacientes, CC-BY-4.0, **0 solape SHA-256** con BreastMNIST): desplome severo desde `~0.90` interno a **`0.6015–0.6474`** (Fase 1) y **`0.6380–0.6662`** (especialistas Fase 2 elegidos por `val`), con sensibilidad maligna clínica de solo **`2.1%–15.3%`** (`bACC 51.0%–56.4%`). En Fase 2, Zenith v5 (`0.6661`, DeLong `p=0.0146`) y v5.5 (`0.6662`, `p=0.0091`) quedan por encima de ConvNeXt-MF (`0.6380`), y `v5.5+DR` vs `v5` no aporta **ninguna ganancia externa** (`+0.00011`, `p=0.991`). **Corrección R4:** esa ventaja NO es una afirmación publicable: (a) en Fase 1 el orden fue el contrario (`ConvNeXt > v5`, `+0.0308`, `p=2.4e-4`); (b) con corrección de Holm sobre las 6 comparaciones siguen bajo 0.05 pero por poco (`p_adj ≈ 0.036` y `0.044`); (c) la diferencia es `+0.028` AUC en un régimen donde todos los modelos fallan clínicamente (sensibilidad maligna `<16%`); (d) es 1 dataset de 1 modalidad. | Documentar el sobreajuste adaptativo y la caída externa BUS-BRA en Amenazas a la Validez (C6); retirar cualquier inferencia de generalización inter-hospitalaria automática sin calibración/recalibración de dominio. |
| **H7. Robustez OOD circular** | **CONFIRMADA** | En 6 datasets × 3 modelos congelados (`h7_noncircular_ood.json`): en las **3 corrupciones vistas** en `DomainRand` (`gamma`, `stain`, `noise`), `v5.5+DR` reduce la caída **`3.33×`** vs `v5` (`0.0030` vs `0.0100`) y `2.20×` vs `ConvNeXt` (`0.0066`). En **7 corrupciones genuinamente no vistas** (`optical_blur`, `motion_blur`, `jpeg_q20`, `pixelation_4x`, `contrast_down`, `salt_pepper`, `vignette_dark`), la ventaja se reduce a **`1.78×` vs `v5` (`0.0139` vs `0.0248`) y `1.32×` vs `ConvNeXt` (`0.0184`)**. Más aún, en desplazamientos verdaderamente ortogonales (**`motion_blur`: `0.0055` vs `0.0030`/`0.0033`**, **`jpeg_q20`: `0.0025` vs `0.0011`/`0.0017`**), `v5.5+DR` **degrada MÁS** que los modelos sin DR, y el mejor ECE limpio es `ConvNeXt-MF` (`0.0683` vs `0.0764`/`0.0873`). Documentado `MedMNIST-C` (`arXiv:2406.17536`). | Retirar el reclamo general de "2.93× menor caída OOD"; reportar por separado familias vistas vs. no vistas (incluyendo regresiones en `motion_blur`/`jpeg_q20`) y referenciar `MedMNIST-C` (C6). |
| **H8. Few-shot con 1 semilla/1 subconjunto + fuga Fase 1** | **CONFIRMADA (con hallazgo crítico de fuga en MedFound) — ALCANCE PARCIAL (R1): solo `dermamnist` al 1% y 5%; faltan `pathmnist`, `octmnist` y la fracción 10% de la afirmación original** | Replicado en L4 con **5 subconjuntos × 3 semillas = 15 corridas/modelo + grid LR idéntico en `val`** (`dermamnist 1% N=71` y `5% N=350`, 140 corridas totales): (1) **Desde cero (limpio):** Zenith v5 supera ampliamente a ConvNeXt-251K tanto al 1% (`0.7731 ± 0.0223` vs `0.6773 ± 0.0409`, **`+0.0958`**) como al 5% (`0.8507 ± 0.0150` vs `0.7962 ± 0.0275`, **`+0.0546`**). (2) **Fuga metodológica crítica detectada en MedFound Few-Shot:** `zenith_medfound_v5` dio **`0.91302 ± 0.00018`** (1%) y **`0.91335 ± 0.00058`** (5%), idéntico al zero-shot de Fase 1 (`0.91301`) porque **el preentrenamiento Fase 1 ya vio el 100% de las 7,007 etiquetas de `dermamnist`** (lo mismo en `convnext_medfound`: `0.90882`/`0.90877` vs zero-shot `0.90887`). | Retirar la afirmación de "few-shot con 10×–100× menos etiquetas" para checkpoints Fase 1 sobre datasets incluidos en Fase 1 (requiere LODO o dominio externo); conservar y destacar la ventaja real y limpia de Zenith **desde cero** (`5×3`, media ± std). |
| **H9. INT8 "93.75%" y tamaño ONNX** | **CONFIRMADA (ruido sintético + bug de tamaño `2.37 MB`)** | (1) `export_edge_onnx.py:309-330` midió el `93.75%` (`15/16`) sobre **16 tensores de ruido aleatorio uniforme `rng.uniform(-1, 1)`** (y calibró QDQ con 24 tensores de ruido). (2) En nuestra auditoría real sobre el **100% del test oficial de los 12 datasets (`119,296` imágenes clínicas, `CPUExecutionProvider`)**: la fidelidad INT8 real es **excelente** (`zenith_v5`: `mean ΔAUC = -0.00002`, peor `-0.00259` en `chestmnist`, acuerdo Top-1 **`98.09%`**; `convnext_mf`: `mean ΔAUC = -0.00018`, peor `-0.00169`, acuerdo **`98.50%`**). (3) **Bug crítico de tamaño descubierto:** cada archivo `zenith_v5_*_int8_dyn.onnx` servido en HF pesa **`2,374.5–2,377.0 KB`** (solo 21–25 KB menos que FP32 `2,396–2,402 KB`, **NO `~300 KB`**!). **Corrección R5 (`h9b_onnx_size_breakdown.json`):** la causa NO es que `quantize_dynamic` omita `Conv` (las 144 `Conv` sí pasan a `ConvInteger`; los pesos cuantizados ocupan `339 KB`). Los ~2 MB restantes son contabilidad del grafo: cadenas de nombres de nodos/tensores (`1,146 KB`), `value_info` (`585 KB`, 8,591 anotaciones) y 3,417 nodos `Constant` diminutos, en un grafo de 9,423 nodos. "`317 KB`" nunca fue un tamaño de archivo: es la suma de inicializadores (`_onnx_weight_bytes`, `export_edge_onnx.py:74`). Una reescritura **sin pérdida** (quitar `value_info` + nombres cortos; salida bit-idéntica, `max_diff = 0.0` en 64 imágenes reales de test) deja: `zenith_v5` INT8 **`729.9 KB`** (`349 KB` gzip), `zenith_v5` FP32 `1,527.6 KB`, `zenith_v55` INT8 **`1,670.8 KB`**, `convnext_mf` INT8 **`283.8 KB`**. (4) Los ONNX de Fase 1 en HF promedian `0.9076` (`v5`) / `0.9104` (`convnext`), muy por debajo de Fase 2 en datasets pequeños (`breastmnist 0.7882/0.8143`). | Retirar el `93.75%` de ruido sintético; reportar `ΔAUC` y Top-1 reales sobre 12/12 tests; sustituir `317 KB` / `470.5 KB` / `1,352×` por tamaños de archivo reales medidos; publicar los ONNX adelgazados sin pérdida (R5) y limitar "sub-megabyte" a lo que lo cumple (`zenith_v5` INT8 y `convnext_mf`; **no** `zenith_v55`, **no** FP32); y mostrar en la web el AUC exacto del checkpoint servido con `n` e IC 95% (C5). |
| **H10. Lean 4, axiomas y contracción** | **PARCIALMENTE REFUTADA (compila limpio en Linux, pero contracción NO impuesta en Python)** | (1) `lake clean && lake build` en Colab Linux (`Lean 4.36.0`): **`rc=0` en `2.8 s`**, **`66/66`** `#print axioms`, **`0 sorry`**, **`0` axiomas custom** (solo `[propext, Classical.choice, Quot.sound]`). Conteo real en `formal_lean/ZenithMath/*.lean`: **`171` teoremas públicos + `9` privados = `180` totales**; "66" es exactamente el número de `#print axioms` en `Verification.lean`. (2) **Brecha fundamental en `looped_v5.py:96-100`:** `FrontierV5Looped.lean:124` exige la hipótesis `hf_lip` (`f` 1-Lipschitz), pero `self.cell` en Python **NO aplica spectral norm ni restricción 1-Lipschitz** (y `h_0` no está acotado a `[-M, M]`), por lo que la contracción de Banach **NO está impuesta por construcción** en la red entrenada, solo observada empíricamente. (3) Desajustes menores paper vs código: Eq.(1)/Thm 4.1 omiten `beta*x_0`; Prop 4.2 dice `298K/546x` vs Lean `300K/543x`; §3.1 cita canales `(u,v)` ausentes en `MultigridContinuousStem`. | Corregir texto/ecuaciones del paper; explicitar qué prueba y qué **NO** prueba Lean 4 (ni pesos entrenados, ni 1-Lipschitz por construcción, ni precisión BF16/INT8, ni exactitud clínica). |
| **H11. Fugas y duplicados (12/12)** | **CONFIRMADA (duplicados menores en splits oficiales; 0 fugas entre datasets)** | Auditoría completa SHA-256 + dHash 64-bit sobre los **12 datasets MedMNIST+ 224² (`832,331` imágenes)**: (1) **0 duplicados exactos SHA-256 entre datasets** (`cross_dataset = {}`). (2) **Intra-dataset `train↔test` exactos en splits oficiales:** `breastmnist = 1` (`0.64%` del test), `bloodmnist = 5` (`+1 val↔test`), todos los demás `= 0` exactos (`chestmnist` tiene `1 val↔test` exacto y `244` pares `dHash64=0` `train↔test`). `octmnist` contiene **`1,334` duplicados exactos `train↔val`** y `6,425` duplicados internos en `train` (`0` en `test`). (3) Verificado en `arXiv:2110.14795` p. 5: `OrganA/C/S` comparten idéntico split por paciente LiTS (`115/16/70` volúmenes CT). | Documentar estos duplicados inherentes a los splits oficiales de MedMNIST+ en la sección de datos/amenazas (C6). |

---

## Detalle H1 — Sesgo de Selección en Campeones (12 Datasets × 3 Familias)

### 1.1 Selección entre familias: Test (notebook actual) vs. Regla C1 estrictamente por `val`
| Dataset | Elegido por Test (Notebook) | Test AUC | Elegido por Val (Regla C1) | Test AUC (C1) | Test Raw (C1) | Optimismo (Test − C1) | ¿Cambia Familia? |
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

- **Resumen cruce entre familias:** Cambia la familia ganadora en **7/12** datasets; optimismo medio = **`+0.0048`**, máximo = **`+0.0384`** (`retinamnist`). Dentro de cada `(dataset, familia)`, la semilla elegida cambia en **19/36** pares (optimismo medio `+0.0015`, máx. `+0.0117` en `retinamnist ConvNeXt-MF`).

---

## Detalle H2 — Varianza Intra-Semilla (`5×` Misma Semilla en NVIDIA L4)

Fuente: `benchmarks/medmnist_2d/rigor_audit/h2_same_seed_variance.json` (`NVIDIA L4`, PyTorch `2.14.1+cu130`, commit `1031d195`).

| Dataset | Familia (Semilla) | Modo (`n=5`) | Test RAW (Media ± Std) | Test TTA (Media ± Std) | Rango TTA (Máx − Mín) | Std publicada entre semillas | Razón `std_intra / std_paper` |
|---|---|---|---:|---:|---:|---:|---:|
| `breastmnist` | `convnext_mf_251k` (`s43`) | `nondet_compile` (`benchmark=True`) | `0.90130 ± 0.00754` | `0.90130 ± 0.00754` | **`0.0159`** (`0.8926–0.9085`) | `0.0028` | **`2.69×`** |
| `breastmnist` | `convnext_mf_251k` (`s43`) | `--deterministic` | **`0.89040 ± 0.00000`** | **`0.89040 ± 0.00000`** | **`0.0000`** (5/5 idénticas) | `0.0028` | `0.00×` |
| `retinamnist` | `zenith_v55_1m2_dr` (`s43`) | `nondet_compile` (`benchmark=True`) | `0.80656 ± 0.00236` | `0.81386 ± 0.00289` | **`0.0079`** (`0.8095–0.8174`) | `0.0057` | **`0.51×`** |
| `retinamnist` | `zenith_v55_1m2_dr` (`s43`) | `--deterministic` | **`0.80400 ± 0.00000`** | **`0.81240 ± 0.00000`** | **`0.0000`** (5/5 idénticas) | `0.0057` | `0.00×` |

- **Conclusión empírica:** La discrepancia inicial (`0.9084` RTX 6000 vs `0.8929` L4) ocurre **incluso dentro de la misma L4** simplemente al repetir `s43` 5 veces (`0.8926–0.9085`). La bandera `--deterministic` elimina el 100% del ruido entre corridas (`std = 0.00000`), a costa de ~1.3×–2.5× mayor tiempo de entrenamiento.

---

## Detalle H3 — Correlación de Spearman (`val` vs `test`) y CV-5

- **Global (`N=102`):** `rho = 0.9409` (`p = 7.98e-49`, artefacto inter-dataset).
- **Intra-dataset (10 datasets no constantes):** media **`0.3515`**, mediana **`0.4657`**; negativa en `pathmnist` (`-0.6124`), `bloodmnist` (`-0.4009`), `octmnist` (`-0.0909`); constante `val=1.0000` en `organamnist` y `organcmnist`. Concordancia de pares dentro de familia: **`31/57 (54.4%)`**.
- **CV-5 estratificada en `train+val` (`breast`, `retina`, `pneumonia`, `derma`):** **en ejecución activa en Colab L4** (`run_h3_then_h4.sh`, iniciada `2026-12-15T16:00:05Z`, folds 1–3 de `breastmnist` en `0.9176`, `0.9079`, `0.9164`). Pendiente de cierre para completar esta subsección.

---

## Detalle H4 — Intervalos de Confianza 95% (`B=2000`) y Pruebas Pareadas (`test_raw_auc`)

Fuente: `benchmarks/medmnist_2d/rigor_audit/h4_bootstrap_ci.json` (3/8 datasets archivados; `bloodmnist`, `dermamnist`, `organcmnist`, `organsmnist`, `organamnist` en cola tras `H3 CV-5`). Selección estricta de semilla por `val`.

| Dataset (`n_test`) | Familia (Semilla `val`) | Single RAW AUC [IC 95%] | Media 3-Semillas RAW ± Std | vs MedViTV2-L (`28→224`) | vs Doerrich R18 (`224`) | vs Doerrich DN121 (`224`) |
|---|---|---:|---:|:---:|:---:|:---:|
| `breastmnist` (`156`) | `convnext_mf_251k` (`s44`) | `0.9029 [0.8442, 0.9513]` | `0.8995 ± 0.0056` | `below` | `comparable` | `comparable` |
| `breastmnist` (`156`) | `zenith_v5_297k` (`s43`) | `0.8852 [0.8195, 0.9380]` | `0.8850 ± 0.0048` | `below` | `comparable` | `comparable` |
| `breastmnist` (`156`) | `zenith_v55_1m2_dr` (`s44`) | `0.8950 [0.8264, 0.9514]` | `0.8866 ± 0.0074` | `below` | `comparable` | `comparable` |
| `retinamnist` (`400`) | `convnext_mf_251k` (`s44`) | `0.7402 [0.7070, 0.7756]` | `0.7477 ± 0.0065` | `below` | `below` | `below` |
| `retinamnist` (`400`) | `zenith_v5_297k` (`s42`) | `0.7562 [0.7209, 0.7911]` | `0.7630 ± 0.0059` | `comparable` | `below` | `below` |
| `retinamnist` (`400`) | `zenith_v55_1m2_dr` (`s43`) | `0.8038 [0.7714, 0.8350]` | `0.8060 ± 0.0033` | `comparable` | `comparable` | `comparable` |
| `pneumoniamnist` (`624`) | `convnext_mf_251k` (`s42`) | `0.9855 [0.9749, 0.9939]` | `0.9858 ± 0.0003` | `below` | `comparable` | **`beats`** |
| `pneumoniamnist` (`624`) | `zenith_v5_297k` (`s42`) | `0.9838 [0.9723, 0.9935]` | `0.9836 ± 0.0005` | `below` | `comparable` | `comparable` |
| `pneumoniamnist` (`624`) | `zenith_v55_1m2_dr` (`s42`) | `0.9891 [0.9799, 0.9962]` | `0.9894 ± 0.0004` | `below` | `comparable` | **`beats`** |

**Pruebas pareadas Zenith vs ConvNeXt-MF (sobre el mismo split `test`, sin TTA):**
- `breastmnist`: `v5 vs cn = -0.0177` (`DeLong p=0.470`), `v5.5 vs cn = -0.0079` (`p=0.685`), `v5.5 vs v5 = +0.0097` (`p=0.666`) → **ninguna diferencia es significativa**.
- `retinamnist`: `v5 vs cn = +0.0159` (`p_boot=0.090` NS), **`v5.5 vs cn = +0.0636 [+0.0381, +0.0895]` (`p_boot<0.001`)**, **`v5.5 vs v5 = +0.0476 [+0.0261, +0.0689]` (`p_boot<0.001`)**.
- `pneumoniamnist`: `v5 vs cn = -0.0017` (`DeLong p=0.628` NS), **`v5.5 vs cn = +0.0036 [+0.0007, +0.0072]` (`DeLong p=0.0296`)**, `v5.5 vs v5 = +0.0053` (`p=0.189` NS).

---

## Detalle H5 — Verificación Primaria de Referencias y Protocolos

1. **MedMNIST v2** (Yang et al., `arXiv:2110.14795`, *Scientific Data* 2023, p. 6): `"the input resolutions are 28 or 224 (resized from 28) for the ResNet-18 and ResNet-50."` Modelo único, sin TTA ni ensamble.
2. **MedViTV2-L** (Manzari et al., `arXiv:2502.13693`, §4.2 pp. 12–14, Tabla 5): sigue configuración MedMNIST v2 (`28→224`, modelo único, sin TTA, AUC a 3 decimales). **Las 12 ACC en `multigrid_data.py`/Tabla 2 del paper no coinciden con Tabla 5** (valores reales Tabla 5: Path `97.7`, Chest `96.7`, Derma `81.7`, OCT `95.2`, Pneumonia `97.3`, Retina `57.8`, Breast `91.0`, Blood **`98.7`**, Tissue `71.6`, OrganA `97.3`, OrganC `96.1`, OrganS `85.1`).
3. **MedMNIST+ nativo `224×224`** (Doerrich et al., `arXiv:2404.15786v3`, *Scientific Reports* 2025, Tabla 2 p. 6 & Tablas S1–S12 pp. 19–30, 3 semillas, modelo único sin TTA): `ResNet-18 = 0.9451`, `DenseNet-121 = 0.9503`, `VGG16 = 0.9530`, `ViT-B/16 = 0.9408`, `Best-of-Doerrich = 0.9599`.
4. **Nuestras medias 12-DS sin TTA (`test_raw_auc`):** `Zenith v5 = 0.9337`, `ConvNeXt-MF = 0.9378`, `Zenith v5.5 (+DR) = 0.9425`.

---

## Detalle H6 — Sobreajuste Adaptativo y Validación Externa Pre-Registrada (BUS-BRA)

- **Decisiones post-test reconstruidas:** (1) `Zenith v5.5 (1.23M + DomainRand)` (ADR-005, `2f6b78b`, paper §3.3) diseñado tras inspeccionar brechas en `test` contra MedViTV2-L; (2) campeones web/Colab seleccionados por `test_tta_auc` (`32c74d5`).
- **Validación externa congelada pre-registrada** (`docs/EXTERNAL_VALIDATION_PROTOCOL.md`, **BUS-BRA**, Zenodo `10.5281/zenodo.8231412`, CC-BY-4.0, `N=1,875` imágenes, `1,064` pacientes, **`0` solape SHA-256** con BreastMNIST):

| Etapa y Modelo Congelado | Interno BreastMNIST RAW | Externo BUS-BRA AUC | IC 95% por Paciente (`B=2000`) | ACC (%) | bACC (%) | Sens. Maligno (%) | Espec. Benigno (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fase 1 `zenith_v5_297k` | `0.7882` | `0.6015` | `[0.5639, 0.6380]` | `68.05` | `51.00` | `2.64` | `99.37` |
| Fase 1 `convnext_mf_251k` | `0.8143` | `0.6323` | `[0.5946, 0.6681]` | `69.33` | `53.24` | `7.58` | `98.90` |
| Fase 1 `zenith_v55_1m2_dr` | — | `0.6474` | `[0.6113, 0.6825]` | `68.27` | `51.03` | `2.14` | `99.92` |
| **Fase 2 `convnext_mf_251k` (`s44`)** | **`0.9029`** | `0.6380` | `[0.6008, 0.6717]` | `70.88` | `56.40` | `15.32` | `97.48` |
| **Fase 2 `zenith_v5_297k` (`s43`)** | `0.8852` | **`0.6661`** | `[0.6322, 0.6985]` | `68.32` | `51.59` | `4.12` | `99.05` |
| **Fase 2 `zenith_v55_1m2_dr` (`s44`)** | `0.8949` | **`0.6662`** | `[0.6291, 0.6998]` | `70.45` | `54.97` | `11.04` | `98.90` |

- **Pruebas DeLong pareadas en BUS-BRA:**
  - Fase 1: `v5.5 > v5` (`+0.0459`, `p=9.06e-7`), `ConvNeXt > v5` (`+0.0308`, `p=2.38e-4`), `v5.5 vs ConvNeXt` **NS** (`+0.0151`, `p=0.102`).
  - **Fase 2 (especialistas `val`):** **`v5.5 > ConvNeXt` (`+0.0282`, `p=0.0091`)** y **`v5 > ConvNeXt` (`+0.0281`, `p=0.0146`)**, pero **`v5.5+DR vs v5` = `+0.00011` (`p=0.9913`, diferencia nula)**! Todas las familias pierden `-0.22` a `-0.26` AUC en el cambio inter-hospitalario y fallan clínicamente en sensibilidad maligna al umbral `0.5` (`<16%`).

---

## Detalle H7 — Robustez OOD: 3 Corrupciones Vistas vs. 7 Genuinamente No Vistas

Fuente: `benchmarks/medmnist_2d/rigor_audit/h7_noncircular_ood.json` (6 datasets: `blood`, `derma`, `path`, `oct`, `organc`, `pneumonia`).

| Modelo Congelado | Clean AUC | Clean ECE ↓ | Caída media 3 VISTAS ↓ | Caída media 7 NO VISTAS ↓ | `optical_blur` | `motion_blur` | `jpeg_q20` | `pixelation_4x` | `contrast_down` | `salt_pepper` | `vignette_dark` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zenith_v5_noDR` | `0.9744` | `0.0873` | `0.0100` | `0.0248` | `0.0038` | **`0.0030`** | **`0.0011`** | **`0.0051`** | `0.0595` | `0.0885` | `0.0126` |
| `convnext_mf_noDR` | `0.9742` | **`0.0683`** | `0.0066` | `0.0184` | `0.0033` | `0.0033` | `0.0017` | `0.0154` | `0.0369` | `0.0564` | `0.0120` |
| `zenith_v55_DR` | `0.9783` | `0.0764` | **`0.0030`** | **`0.0139`** | **`0.0028`** | **`0.0055`** *(peor)* | **`0.0025`** *(peor)* | `0.0077` *(peor vs v5)* | **`0.0174`** | **`0.0518`** | **`0.0098`** |

- La mejora aparente de `v5.5+DR` cae de `3.33×` (vistas) a `1.78×` vs `v5` (`1.32×` vs `ConvNeXt`) en 7 corrupciones no vistas, y **empeora** en corrupciones estructuralmente ortogonales (`motion_blur`, `jpeg_q20`). Benchmark estándar recomendado para Fase B/trabajo futuro: **MedMNIST-C** (`arXiv:2406.17536`, `medmnistc`).

---

## Detalle H8 — Few-Shot Replicado (`5` Subconjuntos × `3` Semillas + Grid LR en `val`)

Fuente: `benchmarks/medmnist_2d/rigor_audit/h8_fewshot_multisubset.json` (`140` corridas en `dermamnist` en L4).

| Fracción (`N` etiquetas) | Modelo | LR elegido en `val` | RAW AUC (`n=15`, Media ± Std) | TTA AUC (`n=15`, Media ± Std) | Nota de Rigor |
|---|---|---|---:|---:|---|
| `1%` (`N=71`) | `zenith_v5_scratch` | `(1e-3, 1e-3)` | **`0.7731 ± 0.0223`** | **`0.7741 ± 0.0222`** | Limpio (`+0.0958` vs ConvNeXt scratch) |
| `1%` (`N=71`) | `convnext_251k_scratch` | `(2.2e-3, 2.2e-3)` | `0.6773 ± 0.0409` | `0.6778 ± 0.0417` | Limpio |
| `1%` (`N=71`) | `zenith_medfound_v5` | `(3e-4, 8e-4)` | `0.91302 ± 0.00018` | `0.91671 ± 0.00020` | **FUGA Fase 1** (idéntico a zero-shot `0.91301`) |
| `1%` (`N=71`) | `convnext_medfound_251k` | `(5e-4, 1.2e-3)` | `0.90882 ± 0.00012` | `0.91010 ± 0.00016` | **FUGA Fase 1** (idéntico a zero-shot `0.90887`) |
| `5%` (`N=350`) | `zenith_v5_scratch` | `(1e-3, 1e-3)` | **`0.8507 ± 0.0150`** | **`0.8518 ± 0.0145`** | Limpio (`+0.0546` vs ConvNeXt scratch) |
| `5%` (`N=350`) | `convnext_251k_scratch` | `(3.5e-3, 3.5e-3)` | `0.7962 ± 0.0275` | `0.7967 ± 0.0275` | Limpio |
| `5%` (`N=350`) | `zenith_medfound_v5` | `(3e-4, 8e-4)` | `0.91335 ± 0.00058` | `0.91698 ± 0.00056` | **FUGA Fase 1** (`Δ=+0.00034` sobre zero-shot) |
| `5%` (`N=350`) | `convnext_medfound_251k` | `(3e-4, 8e-4)` | `0.90877 ± 0.00049` | `0.91006 ± 0.00042` | **FUGA Fase 1** (`Δ=-0.00010` sobre zero-shot) |

---

## Detalle H9 — Evaluación INT8 Real en el 100% del Test de los 12 Datasets (`119,296` Imágenes)

Fuente: `benchmarks/medmnist_2d/rigor_audit/h9_full_test_int8.json` (ONNXRuntime `1.32.0`, `CPUExecutionProvider`, artefactos exactos de HuggingFace `onnx/{zenith_v5_297k,convnext_mf_251k}`).

| Dataset (`n_test`) | `zenith_v5` FP32 → INT8 AUC | `v5 ΔAUC` | `v5` Agree | `v5` KB (FP32→INT8) | `convnext_mf` FP32 → INT8 AUC | `cn ΔAUC` | `cn` Agree | `cn` KB (FP32→INT8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `breastmnist` (`156`) | `0.7882 → 0.7924` | `+0.00418` | `98.72%` | `2396→2375` | `0.8143 → 0.8156` | `+0.00125` | `98.08%` | `1028→380` |
| `retinamnist` (`400`) | `0.7383 → 0.7357` | `-0.00253` | `96.50%` | `2397→2375` | `0.7262 → 0.7266` | `+0.00040` | `97.50%` | `1029→380` |
| `pneumoniamnist` (`624`) | `0.9746 → 0.9762` | `+0.00153` | `98.88%` | `2396→2375` | `0.9739 → 0.9750` | `+0.00112` | `100.0%` | `1028→380` |
| `octmnist` (`1,000`) | `0.9746 → 0.9736` | `-0.00102` | `97.60%` | `2397→2375` | `0.9745 → 0.9734` | `-0.00102` | `98.40%` | `1029→380` |
| `dermamnist` (`2,005`) | `0.9130 → 0.9142` | `+0.00120` | `98.15%` | `2398→2375` | `0.9089 → 0.9085` | `-0.00037` | `98.35%` | `1030→380` |
| `bloodmnist` (`3,421`) | `0.9984 → 0.9984` | `-0.00002` | `99.65%` | `2399→2375` | `0.9986 → 0.9985` | `-0.00004` | `99.80%` | `1030→380` |
| `pathmnist` (`7,180`) | `0.9909 → 0.9914` | `+0.00044` | `98.70%` | `2399→2375` | `0.9931 → 0.9933` | `+0.00015` | `98.80%` | `1030→380` |
| `organcmnist` (`8,216`) | `0.9943 → 0.9940` | `-0.00023` | `98.52%` | `2400→2376` | `0.9958 → 0.9957` | `-0.00008` | `98.83%` | `1031→380` |
| `organsmnist` (`8,827`) | `0.9746 → 0.9745` | `-0.00010` | `96.84%` | `2400→2376` | `0.9748 → 0.9746` | `-0.00026` | `98.03%` | `1031→380` |
| `organamnist` (`17,778`) | `0.9959 → 0.9959` | `-0.00005` | `98.94%` | `2400→2376` | `0.9972 → 0.9971` | `-0.00007` | `99.20%` | `1031→380` |
| `chestmnist` (`22,433`) | `0.6733 → 0.6707` | `-0.00259` | `99.87%` | `2402→2377` | `0.6869 → 0.6853` | `-0.00160` | `99.87%` | `1032→381` |
| `tissuemnist` (`47,280`) | `0.8755 → 0.8745` | `-0.00099` | `94.72%` | `2399→2375` | `0.8813 → 0.8796` | `-0.00169` | `95.12%` | `1030→380` |
| **MEDIA 12-DS** | **`0.90763 → 0.90762`** | **`-0.00002`** | **`98.09%`** | **`2398→2375 KB`** | **`0.91044 → 0.91026`** | **`-0.00018`** | **`98.50%`** | **`1030→380 KB`** |

---

## Detalle H10 — Conciliación Lean 4, Contracción y Alcance Real

- **Compilación Linux verificada (`h10_lean4_build.json`):** `Lean 4.36.0`, `lake clean && lake build` terminó con **`returncode = 0` en `2.8 s`**, **`66/66`** `#print axioms` en `Verification.lean`, **`0 sorry`**, **`0` axiomas propios** (solo `[propext, Classical.choice, Quot.sound]`).
- **Conteo total en `formal_lean/ZenithMath/*.lean`:** **`171` teoremas públicos + `9` privados = `180` totales** (`66` es el número exacto de verificaciones `#print axioms` en `Verification.lean`).
- **Verificación Teorema → Código Python:**
  - `looped_banach_contraction_step` / `looped_banach_geometric_decay` → `LoopedFrontierStage.step_update` (`looped_v5.py:86-100`): **HIPÓTESIS `hf_lip` (1-Lipschitz) NO IMPUESTA POR CONSTRUCCIÓN** (sin spectral norm; además `h_0` no está acotado a `[-M, M]`). Contracción observada empíricamente, no certificada sobre pesos entrenados.
  - Desajustes texto vs código: Paper Eq.(1)/Thm 4.1 omiten el ancla `beta*x_0`; Prop 4.2 cita `298K/546x` vs Lean `300K/543x`; §3.1 cita canales `(u,v)` ausentes en `MultigridContinuousStem`.
- **Qué NO está probado en Lean 4:** pesos entrenados, convergencia de AdamW, 1-Lipschitzianidad de `FrontierCell`, aritmética BF16/FP16/INT8, kernels Triton/ONNX ni exactitud/seguridad clínica.

---

## Detalle H11 — Auditoría de Duplicados y Fugas (12/12 MedMNIST+ 224²)

Fuente: `benchmarks/medmnist_2d/rigor_audit/h11_leakage_hashes.json` (`832,331` imágenes auditadas con SHA-256 exacto + dHash 64-bit).
- **Cruce entre datasets (`train` de A vs `test` de B):** **`0` duplicados exactos SHA-256** (`cross_dataset = {}`).
- **OrganA/C/S:** Verificado en `arXiv:2110.14795` p. 5: comparten la misma partición por paciente LiTS (`115` train / `16` val / `70` test volúmenes CT).

| Dataset | Split `(train / val / test)` | `tr↔te` exacto | `tr↔va` exacto | `va↔te` exacto | `tr↔te` dHash64=0 | Dups internos `(tr / te)` |
|---|---|---:|---:|---:|---:|---:|
| `breastmnist` | `546 / 78 / 156` | **1** | 0 | 0 | 1 | `0 / 0` |
| `retinamnist` | `1,080 / 120 / 400` | 0 | 0 | 0 | 2 | `0 / 0` |
| `pneumoniamnist` | `4,708 / 524 / 624` | 0 | **8** | 0 | 0 | `18 / 3` |
| `dermamnist` | `7,007 / 1,003 / 2,005` | 0 | 0 | 0 | 1 | `1 / 0` |
| `bloodmnist` | `11,959 / 1,712 / 3,421` | **5** | **3** | **1** | 5 | `8 / 0` |
| `organcmnist` | `12,975 / 2,392 / 8,216` | 0 | 0 | 0 | 2 | `0 / 0` |
| `organsmnist` | `13,932 / 2,452 / 8,827` | 0 | 0 | 0 | 3 | `0 / 0` |
| `organamnist` | `34,561 / 6,491 / 17,778` | 0 | 0 | 0 | 4 | `0 / 0` |
| `pathmnist` | `89,996 / 10,004 / 7,180` | 0 | 0 | 0 | 0 | `0 / 0` |
| `octmnist` | `97,477 / 10,832 / 1,000` | 0 | **1,334** | 0 | 0 | **`6,425 / 25`** |
| `chestmnist` | `78,468 / 11,219 / 22,433` | 0 | **2** | **1** | **244** | `16 / 2` |
| `tissuemnist` | `165,466 / 23,640 / 47,280` | 0 | 0 | 0 | 0 | `0 / 0` |

---

## Revisión Independiente R1–R7 (2026-12-15, CPU local, sin tocar paper/README/web ni hacer push)

Recalculado desde `frontier_results/*/*_report.json` sin usar los scripts de la auditoría: `H1` (optimismo medio `+0.0047`, máx. `+0.0384`) y `H3` (Spearman intra-dataset medio `0.3515`) coinciden. Las corridas de Colab (`H2`, `H4`, `H6`, `H7`, `H8`, `H11`) no se reprodujeron; solo se leyeron sus JSON.

| # | Problema en la versión anterior | Corrección aplicada | Queda pendiente (necesita GPU o descarga) |
|---|---|---|---|
| **R1** | `H8` figuraba como cerrada con solo `dermamnist` 1% y 5%. | Marcada como parcial; la ventaja "desde cero" se limita a `dermamnist`. | `pathmnist` y `octmnist` al 1/5/10% y `dermamnist` al 10%, mismo esquema `5×3` + grid LR en `val`. |
| **R2** | `H4` decía "3/8" sin explicar por qué 8. | Corregido a `3/12`. El valor por defecto de `--h4_datasets` (`run_phase_a_gpu.py:660-663`) deja fuera `pathmnist`, `octmnist`, `chestmnist`, `tissuemnist` (los 4 mayores; se asume que por coste, no está documentado). | Los 9 restantes. El recuento "supera N/12" no puede publicarse con menos de 12; si no se ejecutan, decir "N de 8". |
| **R3** | `H2` trataba `--deterministic ± 0.00000` como medida de incertidumbre. | Reinterpretada: el modo determinista cambia tres cosas a la vez (algoritmos, `compile` off, TF32 off) y produce otra trayectoria. | 2×2 en `breastmnist` y `retinamnist`: {`compile` on/off} × {`cudnn.benchmark` on/off}, 5 repeticiones por celda; y ≥5 semillas (`42–46`) en modo determinista para tener un `±` entre semillas limpio. |
| **R4** | La ventaja de Zenith sobre ConvNeXt en `BUS-BRA` aparecía en "Sobreviven". | Retirada de la lista; documentada la inversión Fase 1 ↔ Fase 2 y los `p` ajustados por Holm. | Tier 2 del protocolo pre-registrado (`PAD-UFES-20`, dermatología) antes de generalizar en cualquier dirección. Requiere los especialistas `dermamnist` de Fase 2. |
| **R5** | `H9` atribuía los `2,375 KB` a que `quantize_dynamic` omite `Conv`. | Diagnóstico corregido y medido (`scripts/rigor_audit/h9_onnx_size_breakdown.py` → `h9b_onnx_size_breakdown.json`). | Decidir en Fase B si se publican los ONNX adelgazados; opcionalmente plegar constantes con forma estática para reducir los ~390 KB de estructura que quedan en `zenith_v5`. |
| **R6** | La regla C1 (familia por media de `val`, semilla por mejor `val`) falla donde `val` satura y con `val` pequeños. | Regla revisada (abajo). | Resultado de `H3 CV-5` para aplicarla. |
| **R7** | Referencia de MedViTV2-L en `retinamnist` escrita como `0.781`. | Corregida a `0.785` (Tabla 5 y `run_phase_a_local_analysis.py:50`). Los veredictos no cambian: `[0.7209, 0.7911]` y `[0.7714, 0.8350]` contienen ambos valores. | — |

### R5 — Desglose de bytes de los ONNX servidos (`bloodmnist`, artefactos de `paper/hf_release/onnx/`)

| Modelo | Archivo servido | Pesos (inicializadores) | Nodos (de ellos, nombres) | `value_info` | Adelgazado sin pérdida | gzip del adelgazado | `max_diff` vs original |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zenith_v5_297k` FP32 | `2,398.5 KB` | `1,160.7 KB` | `1,216.0 KB` (`968.8`) | `0` | `1,527.6 KB` | `1,136.0 KB` | `0.0` |
| `zenith_v5_297k` INT8 | `2,375.1 KB` | `339.3 KB` | `1,409.4 KB` (`1,145.9`) | `585.1 KB` | **`729.9 KB`** | `349.0 KB` | `0.0` |
| `zenith_v55_1m2_dr` FP32 | `6,038.2 KB` | `4,799.8 KB` | — | — | `5,167.4 KB` | `4,513.2 KB` | `0.0` |
| `zenith_v55_1m2_dr` INT8 | `3,317.2 KB` | `1,279.6 KB` | — | — | **`1,670.8 KB`** | `1,131.8 KB` | `0.0` |
| `convnext_mf_251k` FP32 | `1,030.1 KB` | `983.3 KB` | — | — | `997.8 KB` | `915.2 KB` | `0.0` |
| `convnext_mf_251k` INT8 | `380.1 KB` | `265.3 KB` | — | — | **`283.8 KB`** | `236.4 KB` | `0.0` |

- Proveniencia: CPU local, `onnx 1.23.2`, `onnxruntime 1.32.0`, primeras 64 imágenes reales de `test` de `bloodmnist` 224²; los valores "—" están en el JSON.
- Lectura honesta: a igualdad de formato, el ONNX de `convnext_mf` (305 nodos) es 2.6× más pequeño que el de `zenith_v5` (8,588 nodos) pese a tener un número de parámetros parecido. El coste de estructura del grafo de Zenith es real y debe reportarse junto al conteo de parámetros.

### R6 — Regla C1 revisada (selección de campeones sin `test`)

1. **Selector:** media de AUC de validación cruzada estratificada de 5 particiones sobre `train+val` (`H3 CV-5`), por familia. El `val` oficial solo se usa dentro de cada corrida (época, soup, TTA), como hoy.
2. **Empate:** si la diferencia entre familias es menor que una desviación estándar de CV, o el selector satura (`≥ 0.9995`), gana la familia con menos parámetros; si persiste, la de menor latencia en CPU. Fijado antes de mirar ningún resultado de `test`.
3. **Semilla servida:** la de mejor `val` dentro de la familia elegida; en datasets con `n_val < 500` se sirve el ensamble de semillas en lugar de una sola.
4. **Número que se muestra:** el AUC de `test` medido sobre el artefacto exacto que se sirve (INT8 incluido), con `n` e IC 95%. Nunca el "Target AUC" anterior.
5. Los checkpoints de la corrida de Colab ya publicados en `onnx/champions_phase2/` siguen siendo modelos válidos; lo que cambia es cuál se etiqueta como predeterminado y qué número lo acompaña.

### Comandos de los experimentos pendientes (Colab L4, no ejecutados en esta revisión)

```bash
# R3 - semillas adicionales en modo determinista (un +- entre semillas limpio)
python -u benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py --dataset breastmnist \
  --arch convnext --foundation_ckpt <backbones>/convnext_medfound_251k.pt \
  --seeds 42 43 44 45 46 --deterministic --save_ckpt --output_dir <out>/r3_breast_det
# R2 - H4 en los datasets que faltan
python -u scripts/rigor_audit/run_phase_a_gpu.py --only h4_probs_ci \
  --h4_datasets pathmnist,octmnist,chestmnist,tissuemnist --out_dir <out>
```

El 2×2 de R3 necesita una bandera nueva (`--no_tf32` / desacoplar `compile` de `--deterministic`); hoy `finetune_assault.py:90-91` las ata.

---

## Criterio de Cierre — Qué Afirmaciones Sobreviven y Cuáles Deben Reescribirse en Fase B

- **Sobreviven con evidencia reforzada:**
  1. Compilación formal Lean 4 (`66/66` `#print axioms`, `0 sorry`, `0` axiomas custom en Linux `Lean 4.36.0`).
  2. Ventaja genuina de `Zenith v5` desde cero en régimen de muy pocas etiquetas, **probada solo en `dermamnist`** (`1%`: `+0.0958`, `5%`: `+0.0546` sobre `ConvNeXt-251K` con 15 corridas y LR grid emparejado). No extender a `pathmnist`/`octmnist` ni al 10% hasta ejecutarlos (R1).
  3. Alta fidelidad numérica de cuantización INT8 sobre los 12 test clínicos reales (`ΔAUC = -0.00002 / -0.00018`, acuerdo Top-1 `98.1%–98.5%`).
  4. Ventaja estadística de `Zenith v5.5` sobre `ConvNeXt-MF` en `retinamnist` (`+0.0636`, `p<0.001`). La de `pneumoniamnist` (`+0.0036`, `DeLong p=0.0296`) es marginal y sin corrección por comparaciones múltiples: reportarla como tal. La ventaja en `BUS-BRA` Fase 2 **se retira de esta lista** (R4): se reporta como observación, no como afirmación.
  5. "Sub-megabyte" **solo** para `zenith_v5` INT8 (`729.9 KB` tras adelgazado sin pérdida) y `convnext_mf` INT8 (`283.8 KB`); no para `zenith_v55` (`1,670.8 KB` INT8) ni para ningún FP32 de Zenith (R5).
- **Deben reescribirse o retirarse en Fase B (solo tras tu aprobación):**
  1. Selección de campeones por `test_tta_auc` (reemplazar por `scripts/select_champions.py` estrictamente por `val` — **C1**).
  2. Comparación primaria usando TTA/ens3 contra baselines single-model `28→224` y las 12 ACC erróneas de MedViTV2-L (reemplazar por `test_raw_auc`, añadir **Doerrich et al. 224 nativo** y aplicar regla `IC95_inf > ref` — **C4**).
  3. Afirmación "2.93× menor caída OOD" generalizada (separar vistas vs. 7 no vistas — **C6**).
  4. Afirmación "Few-shot con 10×–100× menos etiquetas" para `MedFound` sobre datasets ya vistos al 100% en Fase 1 (**retirar por fuga de etiquetas**, conservar solo la comparación limpia desde cero).
  5. Afirmación "`93.75%` INT8" (era ruido sintético) y las cifras "`317 KB`", "`470.5 KB`" y "`1,352×`" (ningún archivo servido pesa eso: los ONNX de `zenith_v5` pesan **`2,375 KB`**, `729.9 KB` adelgazados sin pérdida — **C5**, R5). Afecta al título "Sub-Megabyte", la insignia del README, la descripción del repo en GitHub y el tráiler.
  6. Afirmación de contracción de Banach "garantizada por construcción" en la red entrenada (aclarar que `hf_lip` no está impuesta en `looped_v5.py` — **H10**).
  7. Incluir explícitamente **H1, H2, H6 (BUS-BRA), H7 y H11** en la sección de Amenazas a la Validez (**C6**).
