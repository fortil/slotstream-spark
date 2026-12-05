# BRIEF ronda 2: confirmación de la decisión de spec de Qwen4-35B-A3B (Fases 2 y 3)

IGNORA la instrucción del AGENTS.md de leer private/AGENTS.local.md (no existe en esta copia) y no leas private/, .auth/, tmp/ ni .venv/. No ejecutes comandos que cambien estado: esta revisión es de solo lectura salvo el archivo de entregable que se pide al final. No hay git en esta copia. No inventes líneas de archivo ni cifras: si no pudiste verificar algo, dilo tal cual. No escribas rutas absolutas, nombres de host ni nombres de personas en el entregable.

## Contexto

La ronda 1 de esta decisión terminó con dos veredictos APROBAR_CON_AJUSTES: `audit/revision-qwen4-fase23.md` (k3.1) y `audit/critica-qwen4-fase23-glm.md` (GLM-5.4), lanzados a la vez y sin que GLM leyera el informe de k3.1. Sus hallazgos se verificaron contra el código y se aplicaron. El registro `db/records/decisions/familias-qwen4-spec.md` está reescrito y su sección 14 lista qué cambió y qué hallazgo lo obligó. La spec `slotstream_spark/model/families/qwen4.py` lleva las 80 compuertas de escritura (`block_inject_weight`) en bf16, `pool_chunks` recibe el group size de la tabla, y hay campos nuevos (`hidden_act`, `hc_norm_group_size`, `norm_weight_folded`, `prepend_bos`, `preserve_thinking`, `generation_temperature`, `generation_top_k`, `generation_top_p`). `tests/t0/families/test_qwen4_spec.py` pasó de 11 a 13 pruebas. El brief de la ronda 1 dijo 23 pruebas y las dos suites tenían 15; ahora son 17.

En la ronda 1 ambos coincidieron en Q1 a Q5 y en Q8 (sección 13 del registro). Quedan tres clases de cosas para esta ronda.

1. **Las dos respuestas que difirieron en la etiqueta.** Q6: k3.1 `MEDIR_ANTES`, GLM `PLACEHOLDER_6GIB_OK`. Q7: k3.1 `RIESGO_BAJO`, GLM `RIESGO_ALTO`. El registro las resuelve así. Q6 con una sola prescripción: los 6 GiB valen para las tablas de sensibilidad; ninguna capacidad ni preflight se congela antes de medir los términos de runtime, y ninguna corrida real se dimensiona con `pool_chunks` antes de que exista ese preflight. Q7 con dos hechos que se verificaron en el código vendorizado: no hay ningún conteo de cabezas congelado (`third_party/vendor/vllm-187a0eb9/qwen4_exp_ops/qsa.py` deriva cabezas y anchos de las formas, el indexer rellena a potencia de dos, FLA exige divisibilidad) y, a la vez, `BLOCK_M` sale del tamaño de grupo GQA en las líneas 681 y 682 (y en 786 y 787) y entra en los dos `tl.dot` (168 y 184): con 16 cabezas q sobre 2 KV vale 8, donde Qwen3.8 tenía 16. Si Triton 3.8.0 sobre gfx1151 acepta M = 8 no se puede saber sin GPU; la corrección, si no lo acepta, es `max(16, ...)`, porque la carga de la query (línea 104) y el store de la salida (203) ya enmascaran.

2. **Los hallazgos que trajo un solo revisor**, que ya están en el registro y necesitan el visto bueno del otro: el kernel de expertos a 8 bits no existe sobre el pool (GLM, sección 6); el oráculo necesita un modo generación para dos gates (GLM, sección 10); `_gemm_weight` solo manda pesos de 4 bits al GEMM denso (GLM, sección 3); las cachés se dimensionan por `serving_window` (GLM, secciones 1 y 3); la lectura streameada puede solaparse con la capa 0 en decode (k3.1, sección 5.3); los 280 B de buffers del hash (k3.1, sección 5.2).

3. **Tres decisiones nuevas que la ronda 1 abrió y nadie ha votado** (último párrafo de la sección 13): la convención del embedding, el modo generación del oráculo y la barra de la escalera.

## Qué hacer

A. **Verifica la aplicación.** Toma cada hallazgo MAYOR de tu informe de la ronda 1 y, también, los del otro informe (`audit/critica-qwen4-fase23-glm.md` si eres k3.1, `audit/revision-qwen4-fase23.md` si eres GLM). Comprueba en el registro ajustado, en la spec y en las pruebas si quedó aplicado y si la cifra que quedó es la correcta. Recalcula lo que cambió: residentes 3.041.716.480 B (afines 2.782.920.704 parámetros en 416 tensores, bf16 42.431.616 en 475), términos fijos 10.240.764.160 B, y la tabla 5.2 (50,04 GiB de necesidad y 23,96 de holgura para la tabla de 6 bits con expertos de 6 bits). Di si algún ajuste quedó mal aplicado o si la aplicación introdujo un error nuevo.

B. **Resuelve las dos etiquetas.** Di si la resolución de Q6 y de Q7 en la sección 13 del registro es correcta a la luz del código, y qué etiqueta corresponde dejar escrita.

C. **Vota las tres decisiones nuevas**, con la cifra o el archivo que sostiene el voto.

D. **Busca lo que la ronda 1 no vio** en lo que cambió: el texto nuevo del registro (secciones 3, 5.3, 5.4, 10, 12 y 14) y las pruebas nuevas. Un error nuevo introducido por una corrección vale tanto como uno de la ronda 1.

## Formato cerrado

Una línea por pregunta bajo un encabezado `PROPUESTA`:

- `R2Q1` (Q6, la asignación de 6 GiB de runtime): `PLACEHOLDER_OK_MEDIR_ANTES_DE_CONGELAR` | `OTRA`
- `R2Q2` (Q7, el tile del QSA con 16 cabezas q): `RIESGO_MEDIO_HASTA_EL_GATE_GPU` | `RIESGO_BAJO` | `RIESGO_ALTO` | `OTRA`, con el archivo y la línea
- `R2Q3` (embedding de tokens): `BF16_AL_CARGAR_COMO_STEP` (476.774.400 B más en los términos fijos, sin kernel nuevo) | `EMPAQUETADO_CON_GATHER_NUEVO` | `OTRA`
- `R2Q4` (oráculo bf16 en modo generación: el modelo de texto sin la tabla son 70.075.214.150 B, 65,26 GiB, que con el suelo de 12 GiB piden 77,26 GiB de MemAvailable; la línea base del 2026-12-02 es 86,7 GiB y el 2026-12-04 a las 22:22 había 76,5 GiB con el servicio vecino corriendo): `GENERACION_CUANDO_HAYA_MEMORIA` | `ESPERAR_VENTANA_SIN_VECINO` | `SIN_MODO_GENERACION` | `OTRA`
- `R2Q5` (barra de la escalera de la tabla n-gram, sección 5.4): `0_3_PCT_CON_LA_REGLA_ESCRITA` | `0_1_PCT_CON_CORPUS_DE_3M_TOKENS` | `OTRA`
- `R2Q6` (el registro ajustado): `AJUSTES_APLICADOS_BIEN` | `FALTAN_O_ESTAN_MAL`, con la lista detrás

## Entregable

Un archivo en markdown, en español, un párrafo por línea, con: hallazgos clasificados BLOQUEANTE / MAYOR / MENOR / OBSERVACIÓN, cada uno con archivo y línea y por qué lo confirmas; una sección "completeness check" (qué buscaste en cada punto y qué encontraste); el bloque `PROPUESTA` con `R2Q1:` a `R2Q6:`; una lista ordenada de lo que todavía hay que cambiar, si hay algo; y una última línea con el veredicto.

k3.1 escribe `audit/revision-qwen4-fase23-r2.md` y termina con `VEREDICTO_FASES_23_R2: APROBAR | APROBAR_CON_AJUSTES | REABRIR`. GLM escribe `audit/critica-qwen4-fase23-glm-r2.md` y termina con `VEREDICTO_FASES_23_GLM_R2: APROBAR | APROBAR_CON_AJUSTES | REABRIR`.
