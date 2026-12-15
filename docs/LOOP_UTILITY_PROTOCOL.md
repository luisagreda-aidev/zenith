# Protocolo — Experimento L1: que iterar aporte (ciclo en V con realimentación)

> **Estado: BORRADOR.** No tiene efecto de pre-registro hasta que se confirme en un commit.
> Ningún entrenamiento de L1 puede tener fecha anterior a ese commit. Después del commit este
> archivo no se edita: cualquier cambio va en la sección "Desviaciones" con fecha y motivo.
> L1 no empieza hasta que la Fase A de `docs/RIGOR_AUDIT.md` esté cerrada.

## 1. Por qué (medido, hallazgo H10b)

Mediciones sobre el modelo fundacional v5 de 297K (Fase 1), partición `val`, CPU.
Scripts: `scripts/rigor_audit/h10b_loop_contraction_pilot.py`, `scripts/rigor_audit/h10b_loop_ablation.py`.
Resultados: `benchmarks/medmnist_2d/rigor_audit/h10b_*.json`.

| Pregunta | Resultado |
|---|---|
| Factor de contracción del paso del bucle de la etapa 4. El teorema `looped_banach_contraction_step` predice `1 − αβ` = 0.80–0.91 | Medido 1.19–47 (mediana 6.4 en el paso 0 y 1.7 en el paso 3). 0 de 96 mediciones por debajo de 1 |
| Constante de Lipschitz local de la celda (la hipótesis `hf_lip` exige ≤ 1) | 4.2–78, mediana 9.9. 0 de 96 por debajo de 1 |
| AUC de `val` con 1 vuelta frente a las 4 entrenadas en la etapa 4 | 1 vuelta es igual o mejor en 5 de 6 datasets (`breast` 0.8638 vs 0.8488; `retina` 0.8200 vs 0.8021; `blood` 0.9987 vs 0.9987) |
| AUC de `val` con 16 vueltas | Baja o queda plano en los 6 |
| Residuo del bucle como detector de errores | Peor que `1 − max prob` en 5 de 6 |
| Pesos de relajación aprendidos en la etapa 4 (`α_t`) | 0.80, 0.59, 0.36, 0.22: el modelo atenúa las vueltas tardías |

Coincide con lo ya publicado en `frontier_results/superpaper/multires_ttc_report.json` (`test`, 224 px):
entre K=1 y K=4 el AUC cambia como mucho 0.0045.

Límites de H10b: es el modelo de Fase 1, no los especialistas de Fase 2; `derma`, `organa` y
`pneumonia` se midieron a 64 px y `retina` a 128 px; los jacobianos son cotas inferiores por
iteración de potencias sobre 8 imágenes por dataset. El test existente
`test_anchored_banach_contraction_empirical` usa `tanh` como mapa, no la celda real.

Lectura: cada vuelta de la etapa 4 relee la misma entrada de 7×7, así que no hay información
nueva que procesar. La hipótesis de L1 es que la iteración aporta cuando trae información nueva.

## 2. Qué se prueba

`zenith_core/frontier/vcycle_v5.py` (`ZenithVCycleV5Net`): tras una pasada, el estado de la
etapa 4 baja y modula las entradas de las etapas 1–3 (FiLM de bajo rango + compuerta espacial
de un canal). La segunda pasada relee las rejillas finas. Pesos del backbone compartidos entre
ciclos; +2,298 parámetros con `base_dim=26` (+0.77 %, supera el tope autoimpuesto de 298K y se
reporta así). En la inicialización la realimentación es la identidad: el especialista
convertido predice exactamente lo mismo que el original (probado en `tests/test_vcycle_v5.py`).

- **L1-P (primaria, confirmatoria):** `V2` supera a `BASE` en AUC de `test`, modelo único, sin TTA.
- **L1-M (mecanismo, descriptiva):** dentro del `V2` entrenado, AUC de `val` del ciclo 2 > ciclo 1
  (`forward_all_cycles`). No sostiene ninguna afirmación por sí sola: se puede cumplir
  empeorando el ciclo 1.
- **L1-S (exploratoria):** `--loop_loss last` frente a `deep` en `BASE`
  (`benchmarks/medmnist_2d/frontier_multigrid/loop_utility.py`).

## 3. Paso 0, antes de entrenar

Repetir la medición de AUC por número de vueltas (K = 1…K+2) en `val` sobre los especialistas
de Fase 2 guardados en H4 (3 semillas, familia v5). Se registra tal cual. No cambia el diseño.

## 4. Brazos (sin rejilla)

| Brazo | Qué es |
|---|---|
| `BASE` | Ajuste fino actual, reentrenado ahora en el mismo entorno. No valen los números históricos |
| `V2` | `BASE` + `ZenithVCycleV5Net.from_specialist(model, cycles=2, feedback_rank=4, feedback_stages=(1,2,3), feedback_max_gain=0.5)` |
| `BASE-last` | `BASE` con `--loop_loss last` (exploratorio) |

Fijo en todos: checkpoint fundacional `zenith_medfound_v5_297k.pt`, mismo calendario y
`--epochs_scale`, semillas 42–46, mismo modo de determinismo y de `--compile`, misma selección
por `val` (época, sopa, TTA). Los parámetros de la realimentación van en el grupo de LR de la
cabeza, con el mismo `weight_decay`.

## 5. Integración pendiente en `finetune_assault.py`

No está hecha (el archivo tenía cambios sin confirmar de R3). Banderas nuevas, apagadas por defecto:

1. `--vcycles N` (1 = comportamiento actual), `--feedback_rank`, `--loop_loss {deep,last}`.
2. Tras construir el especialista Zenith y cargar el checkpoint: si `N > 1`,
   `model = ZenithVCycleV5Net.from_specialist(model, cycles=N, feedback_rank=...)`.
3. **Optimizador:** añadir `{"params": model.feedback_parameters(), "lr": lr_head}`. Los grupos
   actuales solo cubren `backbone` y `classifier`; sin esto la realimentación nunca se entrena.
   Afirmar en código que todo parámetro entrenable está en algún grupo.
4. Pérdida: sustituir la llamada a `deep_supervision_soft_loss` por
   `loop_supervision_loss(..., mode=args.loop_loss)`.
5. Checkpoint y reporte: guardar `vcycles`, `feedback_rank`, `loop_loss`, parámetros totales y
   el AUC de `val` por ciclo.
6. Verificaciones con evidencia: con las banderas apagadas el resultado es idéntico al de antes
   (misma semilla, `--deterministic`); `pytest tests/test_vcycle_v5.py` pasa completo en Colab,
   incluidas las 2 pruebas de la pérdida que en local se omiten.

## 6. Datasets

- Confirmatorios: `dermamnist`, `organsmnist`.
- Exploratorios, sin afirmaciones: `retinamnist`, `breastmnist`.
- Excluidos: los saturados (≥ 0.99), `organa`/`organc` (su `val` es constante) y los grandes
  (`path`, `oct`, `chest`, `tissue`) por coste.

## 7. Análisis

- Métrica principal: AUC de `test` sin TTA, modelo único, media de 5 semillas.
- `V2 − BASE` con bootstrap pareado y estratificado sobre las imágenes de `test` (B = 2000), IC 95 %.
- **Éxito de L1-P:** límite inferior del IC > 0 en el dataset. Holm sobre los 2 confirmatorios.
- **Control de cómputo igual:** `V2` cuesta ~2 pasadas. Se compara también con `BASE-2x`
  (promedio de la imagen y su volteo horizontal, 2 pasadas). Si `V2` no supera a `BASE-2x`, la
  realimentación no es mejor uso del cómputo que un TTA trivial y se dice así.
- Se reporta además: ACC, ECE, latencia ONNX en CPU de cada brazo, parámetros y AUC tras INT8.
- `test` se abre una sola vez, con todo congelado en un JSON confirmado en commit.
- Resultado nulo o negativo: se reporta igual. No se prueban otras variantes (rango, ciclos,
  etapas) sin un pre-registro nuevo.

## 8. Coste conocido

Prueba de humo en CPU (40 pasos, `dermamnist` 64 px, no es un resultado): `V2` tarda 2.0× en
entrenar; latencia PyTorch a 224 px, lote 1: 282 ms (`BASE`) frente a 640 ms (`V2`). Antes de
lanzar: estimación de horas de GPU; si no cabe, se recorta en este orden: `BASE-last`,
exploratorios.

## 9. Lo que este experimento no afirma

- No está cubierto por el desarrollo en Lean 4.
- No arregla H10b: con o sin L1, "Banach-contractivo" no describe al modelo entrenado.

## Desviaciones

(ninguna)
