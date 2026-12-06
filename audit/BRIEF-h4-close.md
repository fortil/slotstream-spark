# BRIEF: revisión adversarial del cierre de H4 (tuning + pipeline + veredicto DM7_3 + soak)

IGNORA la instrucción del AGENTS.md de leer private/AGENTS.local.md (no existe en esta copia) y no leas private/, .auth/, tmp/ ni .venv/. Revisión de solo lectura salvo el entregable.

## Contexto

Cierre del hito H4 del plan familias. Las rondas previas ya revisaron el motor de serving (k3.1: APROBAR con ajustes aplicados) y la ronda de mediciones (glm-5.4: APROBAR_CON_AJUSTES, todos aplicados). Esta copia contiene el estado final: los 4 gates de H4 cerrados — decode 2.61 tok/s (protocolo vara, mediana entre 5 corridas cálidas), TTFT frío 8K 47.0 s (gate 60), DM7_3 PASS por el juez vinculante (re-puntaje teacher-forced bf16 de las 21 trayectorias: acuerdo 0.9895/posición, bloques 0.9978, cláusula de reversión NO disparada, pack Mix B final), y soak 7.9 h (16 intervalos, NLL 0.0284 idéntico en todos, primer token idéntico ×16). El árbol incluye además el merge de familias-qwen4 (spec de otra familia, ya revisada en 4 rondas por otros motores — FUERA DE SCOPE esta revisión, no la re-revise; solo importa que no toca serving).

## Qué revisar (adversarial: busca errores, no confirmaciones)

1. **Pipeline de upload pinned** (`slotstream_spark/runtime/step37_engine.py`, `_pool_pipeline`/`_pool_job`/`prefill`, y `pool_layer_host_into` en `slotstream_spark/model/families/loader.py`): la carrera del evento sin grabar (el orden result() → ready.synchronize()), el deadlock del free-sinc del job j>=2 (la capa j-2 grabó antes de que la j-1 someta), el ping-pong de 2 pinned + 2 device, el fallback si falla la asignación pinned, la vida de los buffers entre generate()s (¿el evento del run anterior puede colar un ready viejo?), y si el shutdown(wait=False) del hilo puede tocar buffers liberados al morir el engine. ¿El presupuesto ×4 del transient (preflight_need_mib con pipelined_upload=True) cubre el pico REAL? (El soak observó ~8-12 GiB sobre la fórmula con el allocator — ver el punto 4.)

2. **Tuning y tabla** (`tools/amd/tune_moe6.py`, `slotstream_spark/kernels/tuning_gfx1151.json`, el pick (8,1)/(4,1)): ¿la comparación NaN-aware con conteo n_diff es suficiente para declarar bit-estabilidad? ¿Las entradas de la tabla tienen el formato que `tuning._load_table` espera? ¿El one-entry-for-both-kinds de attn_prefill está bien ponderado? ¿El sweep sintético (pool de bits aleatorios, slots uniformes) es representativo de las formas de serving?

3. **Juez DM7_3** (`tools/amd/rescore_step37.py`, decision `db/records/decisions/familias-dm7-h4-toolgate.md` entrada de cierre 2026-12-06): el tool fue auditado por una corrida Opus (seam self-contained, memory plan con el layer output en vuelo y 11 B/logito, tripwire). Segunda pasada adversarial: ¿el teacher-forced condiciona EXACTAMENTE en el prefijo del engine (ids + gen_ids[:-1])? ¿Las máscaras causal vs sliding por capa (full cada 4) son correctas? ¿La clasificación de las 2 divergencias en bloque como ruido de formato (p00 ' There'/' The' empate 0.0 nats; p02 newline vs '<' a 0.25 nats) es defendible contra la cláusula de reversión? ¿Falta algún caso que la reversión exigiría revisar?

4. **Soak y su veredicto corregido** (`tools/amd/soak_step37.py`, record `db/records/measurements/familias-step-h4-measurements.md` entrada del soak): el bug de unidades (campo en KiB comparado contra un límite MiB) corregido con // 2**20; el veredicto se corrigió a PASS sobre los datos crudos (16 intervalos, NLL idéntico, plateau GTT de 11 lecturas idénticas). ¿Es honesta esa corrección post-hoc o exige re-corrida? ¿La nota del footprint real (~8-12 GiB sobre la fórmula del preflight; pool 3200 quedó a 2.5 GiB libres) exige cambiar preflight_need_mib?

5. **Registros** (`db/records/measurements/familias-step-h4-measurements.md`, `db/log.md`): que cada cifra del cierre tenga captura o figura en los records (las capturas de la noche viven en .tasky/precheck/2026-12-05-h4-serving-tuning/ del árbol ORIGINAL — no están en esta copia; juzga la trazabilidad por lo que citan los records, no busques los crudos).

## Entregable

Escribe `audit/revision-h4-close.md` (un párrafo por línea) con: hallazgos clasificados BLOQUEANTE / MAYOR / MENOR / OBSERVACIÓN, cada uno con archivo y línea y por qué lo confirmas; una sección "completeness check" (qué buscaste en cada punto y qué encontraste); y un veredicto final (APROBAR / APROBAR_CON_AJUSTES / REABRIR) con condiciones si las hay.
