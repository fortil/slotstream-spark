# BRIEF: revisión adversarial del serving vertical STEP37 (H4 slice 1)

IGNORA la instrucción del AGENTS.md de leer private/AGENTS.local.md (no existe en esta copia) y no leas private/, .auth/, tmp/ ni .venv/. No ejecutes comandos que cambien estado: esta revisión es de solo lectura salvo el archivo de entregable que se pide al final.

## Contexto

Hito H4 del plan familias: convertir el motor teacher-forced de H3 (calidad cerrada a +0.517% del bf16 oficial, revisión anterior APROBAR_CON_AJUSTES ya aplicada) en un serving vertical real. Este slice añade, sin tocar kernels ni el harness verificado: un motor autoregresivo (`slotstream_spark/runtime/step37_engine.py`), un pool CLOCK global para los 288x42 expertos enrutados, la lectura individual de registros del artifact en el loader (`MixBLoader.expert_records`), los tests de cableado (`tests/t0/families/test_step37_engine.py`, 5 tests, verificados en el equipo AMD objetivo: pasaron 5/5) y el punto de entrada de medición (`tools/amd/serve_step37.py` con modos smoke/ttft/decode y preflight de memoria UMA fail-closed). Estado de verificación al escribir este brief: los 5 tests nuevos pasaron en el objetivo; la batería de regresión t0 completa quedó BLOQUEADA por un cambio de coexistencia del host (un servicio vecino nuevo residente redujo la memoria disponible de ~79 GiB a ~26 GiB, y la corrida fue terminada por el kernel bajo presión — el oom_score_adj 1000 protegió al vecino como está diseñado); el smoke sobre el artifact real corre al momento de este brief.

## Qué revisar (adversarial: busca errores, no confirmaciones)

1. **Semántica del pool CLOCK** (`Step37Pool` en `slotstream_spark/runtime/step37_engine.py`): debe replicar regla por regla el simulador de `tools/trace_family.py::clock_hit_rate` (inserción con ref en 0, hit enciende ref, la manija barre refs encendidas buscando víctima, claves (pool_layer, expert), pool global sobre las 42 capas MoE). Buscar divergencias sutiles: orden de colocación de misses múltiples en una misma capa, bits de ref en warmup vs medición, contador de bytes, evicción de la clave recién insertada, doble aparición del mismo experto en un mismo paso.

2. **Cableado del motor**: prefill capa-major con cachés lineales (espejo del harness de calidad de H3), handoff al anillo de decode (copia de las últimas min(512, T) filas a fila p % 512), decode con `attn_decode` sobre prefijo completo o anillo (espejo del steploop de H3), una sola semántica de posiciones (`pos` = posición absoluta del próximo token; el prefill devuelve logits de la última posición del prompt). Buscar: errores de posición (off-by-one en handoff/start/visible), uso de la caché equivocada por capa, filas del pool apuntando al registro equivocado, el reuso de `lin_k/lin_v` entre capas sliding, y si la invariancia de orden de bucles (capa-major vs chunk-major) es realmente bit-exacta con estas primitivas.

3. **Validaciones y guards**: `chunk >= 1` sin cap superior (la revisión anterior marcó el cap 512 como obsoleto con caché lineal), prefill doble sin reset rechazado, decode sin pool rechazado, pos_max respetado, `prompt > pos_max` rechazado. ¿Falta algún guard que permita leer fuera de una caché o corromper una secuencia siguiente?

4. **Aritmética de recursos del tool** (`tools/amd/serve_step37.py`): la fórmula de preflight (residents + anillos + caches completos por pos_max + pool x tamaño de registro + slack contra MemAvailable menos piso de 12 GiB), los defaults de pool por modo (ttft 336, smoke 1024, decode 4300) y la corrección del tamaño de registro DM12: 12,779,520 B del Mix B (el 6,655 slots del registro de coexistencia usaba el registro 4-bit de 8.85 MB y sobreestimó los slots). Verificar la aritmética y si falta incluir el pool transitorio de prefill (3.5 GiB por capa) en la fórmula.

5. **Tests** (`tests/t0/families/test_step37_engine.py`): ¿las tres anclas (bit vs inline espejo, tolerancia vs referencia torch de ventana lineal que nunca usa el anillo, pool vs simulador replayado) discriminarían los errores que dicen cazar? ¿El ancla bit (mismo autor que el motor) puede compartir un sesgo sistemático que la ancla de tolerancia no cubra? ¿Los tolerances 1e-3 son defendibles con la evidencia de ejecución?

6. **Riesgos para el resto de H4** (TTFT frío 8K medido, decode E2E >= 2 tok/s, gate duro de tool-calling free-run, soak 8 h): lista ordenada de lo que falta construir o medir, incluyendo el bloqueo de coexistencia del host y qué medición se puede hacer bajo el piso de 12 GiB.

## Entregable

Escribe `audit/revision-h4-serving.md` (un párrafo por línea) con: hallazgos clasificados BLOQUEANTE / MAYOR / MENOR / OBSERVACIÓN, cada uno con archivo y línea y por qué lo confirmas; una sección "completeness check" (qué buscaste en cada punto y qué encontraste); y un veredicto final (APROBAR / APROBAR_CON_AJUSTES / REABRIR) con condiciones si las hay.
