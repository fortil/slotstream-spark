# BRIEF: revisión adversarial del cierre de H3 kernels (noche familias)

IGNORA la instrucción del AGENTS.md de leer private/AGENTS.local.md (no existe en esta copia) y no leas private/, .auth/, tmp/ ni .venv/. No ejecutes comandos que cambien estado: esta revisión es de solo lectura salvo el archivo de entregable que se pide al final.

## Contexto

Esta noche se cerró el lado kernels del hito H3 (motor Step-3.7-Flash Mix B sobre el equipo AMD): el kernel de atención de prefill, la captura de calidad real (PPL 32 ventanas a través de los kernels del motor), la captura de trazas por regímenes y las proyecciones CLOCK/TTFT. Durante el camino salieron TRES errores de semántica congelada (router con bias sobre probabilidad, rope sliding con llama3, caché lineal para prefill sliding) que se corrigieron y dejaron la calidad del motor a +0.517% del bf16 oficial (la referencia H2 Mix B queda a +0.016%). Todo está en main, commits de esta noche: el merge del trabajo previo, el kernel de prefill, los fixes de semántica, el cierre de calidad y el cierre de workloads. Los registros: db/records/measurements/familias-step-h3-s09-prefill.md, familias-step-h3-quality.md, familias-step-h3-workloads.md.

## Qué revisar (adversarial: busca errores, no confirmaciones)

1. **Semántica de kernels** (`slotstream_spark/kernels/attn_step37.py`): el kernel de prefill (máscara causal y de ventana por tramos, lo por tile para evitar NaN de bloques totalmente enmascarados, addressing lineal vs anillo con cache_ring) y el de decode. Verificar contra las convenciones documentadas en el propio archivo y contra la semántica oficial descrita en el docstring. Buscar: invariantes roto (BM/BN vs ventana), casos de frontera (pos0=0, T=1, T múltiplo/impar de BM, ventana vs pos0), la nota de drift de ulps por signos de cero en el MMA.

2. **Completitud de los fixes** (`slotstream_spark/model/families/backend_ops.py`, `ref_cpu.py`, `step37.py`): ¿queda ALGÚN otro punto del árbol usando las convenciones viejas (bias sobre logits, normalización sobre todos los expertos, rope sliding sin llama3)? Buscar llamadas y docstrings inconsistentes.

3. **Harness de calidad** (`tools/amd/quality_step37.py`): el bucle layer-major sobre las ventanas (los caches lineales por capa se reusan entre ventanas sin zero-fill — ¿puede una fila con basura ser leída?), la gestión del pool (streaming por capa, límites de memoria UMA), la captura de trazas (--save-traces), el scoring lm_head teacher-forced, y el argumento --rows-file sin pin de sha (¿queda algún camino que deba validar y no valida?).

4. **Trazas y proyecciones** (`tools/trace_family.py`, `slotstream_spark/config/h_curve_step37_gfx1151.json`, el simulador CLOCK embebido en trace_family): semántica del CLOCK (warmup 20%, hand, ref bits), formato trace-*.npz compatible con tools/h_curve.py, y si las cifras del registro familias-step-h3-workloads.md (t_model 110.1 ms peor caso, TTFT 44.9 s peor caso) siguen de los insumos que dice el registro.

5. **Registros db**: los tres registros nuevos — ¿cada cifra tiene respaldo en las capturas listadas? ¿algún veredicto sobreafirma? ¿los items pendientes (trazas decode, prefill tuneado) están marcados como H4 y no como cerrados?

6. **Riesgos para H4** (serving + acceptance: decode >= 2 tok/s E2E, TTFT frío 8K <= 60 s medido, tool-calling free-run como gate duro, soak 8 h): lista ordenada de lo que falta construir o medir.

## Entregable

Escribe `audit/revision-h3-noche.md` (un párrafo por línea) con: hallazgos clasificados BLOQUEANTE / MAYOR / MENOR / OBSERVACIÓN, cada uno con archivo y línea o registro y por qué confirma; una sección "completeness check" de los tres fixes (lo que buscaste y qué encontraste); y un veredicto final (APROBAR / APROBAR_CON_AJUSTES / REABRIR) con condiciones si las hay.
