# BRIEF: decisión de spec de la familia Qwen4-35B-A3B (Fases 2 y 3)

IGNORA la instrucción del AGENTS.md de leer private/AGENTS.local.md (no existe en esta copia) y no leas private/, .auth/, tmp/ ni .venv/. No ejecutes comandos que cambien estado: esta revisión es de solo lectura salvo el archivo de entregable que se pide al final. No hay git en esta copia. No inventes líneas de archivo ni cifras: si no pudiste verificar algo, dilo tal cual.

## Contexto

Esta copia es la rama `familias-qwen4` de slotstream-spark. El proyecto sirve familias de modelo streameando sus expertos MoE desde NVMe. Step-3.7-Flash (familia STEP37: residentes 8-bit g64, expertos 6-bit g64 en un pool CLOCK global) está en producción de pruebas, y Qwen3.8-Flash-Next (arquitectura `qwen4_exp`) es la familia original del repo, que comparte el modelo de texto con Qwen4-35B-A3B (arquitectura `qwen4_moe`) salvo los tamaños. La rama abre Qwen4-35B-A3B sin escribir todavía packer, kernels ni motor: lo que existe es la spec congelada, su evidencia y una propuesta de política de pesos que hay que decidir. Un ciclo previo (k3.1) revisó las Fases 0 y 1 con veredicto APROBAR_CON_AJUSTES y sus ajustes están aplicados.

Lo que se decide aquí:

- `db/records/decisions/familias-qwen4-spec.md`: la propuesta. Política de pesos, la decisión sobre la tabla n-gram (residente cuantizada, streameada o excluida), capacidad de pool, layout de registro, plan de trabajo, gates y ocho preguntas abiertas (su sección 13).
- `slotstream_spark/model/families/qwen4.py`: la spec congelada (`QWEN4`) y las funciones puras de tamaño (`expert_record_layout`, `parameter_counts`, `storage_class`, `resident_bytes`, `ngram_table_bytes`, `pool_chunks`).
- `tests/t0/families/test_qwen4_spec.py` y `tests/t0/families/test_qwen4_metadata.py`: las pruebas, que comparan la spec contra `third_party/qwen4-35b-a3b-metadata/` (config, tabla de tensores, buffers del hash, template, manifiestos). Pasan en la máquina del autor (23 pruebas); en esta copia no hay numpy ni jinja2, así que no puedes correrlas, pero puedes recalcular cada cifra a mano o con python puro.
- `db/records/decisions/familias-qwen4-checkpoint.md` y `db/records/decisions/familias-qwen4-reuse.md`: el pin descargado y el mapa de reutilización ya corregido.

Referencias para juzgar la propuesta: `third_party/transformers-5.26.0-qwen4_moe/` (modelado oficial), `third_party/qwen4-35b-a3b-metadata/`, `third_party/qwen38-flash-next-metadata/MODEL_CARD.md` (build MLX comunitario del modelo hermano, con su tabla de coste por cuantización), `db/records/decisions/familias-dm6-dm12-coexistence.md` (techo de 74 GiB), `db/records/decisions/familias-dm7-step-weights-v3.md`, `db/records/measurements/familias-step-h2-mix.md`, `familias-step-h3-spike.md`, `familias-step-h3-quality.md`, `familias-step-h3-workloads.md`, `familias-step-h4-serving.md`, y el código de la ruta Step (`slotstream_spark/model/families/`, `runtime/step37_engine.py`, `kernels/`, `model/ngram_hash.py`, `kernels/rows.py`, `memory/`).

## Qué hacer (adversarial: busca errores, no confirmaciones)

1. **Aritmética.** Recalcula con las fuentes y contra el registro: parámetros por clase de peso (2.825.352.320 residentes, de los que 39.810.176 en bf16), bytes de residentes (3.039.258.880), filas y bytes de la tabla en cada formato, el registro de experto (2.555.904 B, 420 por chunk, 25 chunks para 10.240), los términos fijos (10.238.306.560 B con la asignación de 6 GiB), y la tabla de memoria de la sección 5.2 (necesidad y holgura de cada combinación bajo 74 GiB). Di si alguna cifra está mal y cuánto.

2. **La spec contra el checkpoint.** Comprueba los campos de `QWEN4` contra `third_party/qwen4-35b-a3b-metadata/config.json` y `tensors.csv`, y las afirmaciones del docstring y de la sección 2 contra `modeling_qwen4_moe.py` (normas, router, compuerta del experto compartido, indexer, RoPE, mixer final, PLE). Busca lo que la spec congela mal y lo que debería congelar y no congela.

3. **Las pruebas.** Lee las dos pruebas nuevas y di qué afirman de más (una expectativa que no se deriva de su fuente) y qué no cubren.

4. **La decisión n-gram (sección 5).** ¿Es correcta la lectura de las dos evidencias (el informe de diseño arXiv:2608.30320, Tablas 7 y 9, y la model card comunitaria)? ¿Es (a) residente a 6-bit la opción correcta por defecto para este host, o hay un argumento numérico o de calidad que incline a otra? ¿La escalera de medición propuesta cierra la decisión o la deja abierta?

5. **El contrato numérico y los huecos (secciones 3 y 10).** Verifica contra el código cada trampa listada y cada hueco con su esfuerzo. Falta alguno que cambie el orden de trabajo.

6. **Los gates (sección 12).** ¿Son medibles tal como están escritos y con las condiciones al lado? ¿Alguno es injustificado o falta uno que el proyecto exigió a Step-3.7?

## Las ocho preguntas: respóndelas en formato cerrado

Da una línea por pregunta, con el código exacto de la opción que recomiendas y una frase de justificación con la cifra o el archivo que la sostiene.

- `Q1` (formato por defecto de la tabla n-gram): `6BIT_RESIDENTE` | `4BIT_G32_RESIDENTE` | `8BIT_RESIDENTE` | `STREAMED`
- `Q2` (bits de los expertos enrutados por defecto): `6BIT` | `8BIT`
- `Q3` (construir la tabla streameada en esta iteración): `NO` | `SI`
- `Q4` (cómo obtener el oráculo bf16, que necesita transformers 5.26.0): `SEPARADO` | `ACTUALIZAR_EL_DE_SERVICIO` | `OTRA_VIA`
- `Q5` (tokenizer): `SOLO_ENCODER_REFERENCIA` | `AMBOS`
- `Q6` (la asignación de 6 GiB de runtime como placeholder): `PLACEHOLDER_6GIB_OK` | `MEDIR_ANTES`
- `Q7` (riesgo de que el código vendorizado de QSA, indexer o FLA suponga 24 o 48 cabezas): `RIESGO_ALTO` | `RIESGO_BAJO` | `NO_VERIFICABLE`, con el archivo y la línea si lo encontraste
- `Q8` (pool en el primer slice, siendo que con todos los expertos residentes el pool CLOCK no falla): `POOL_COMPLETO` | `POOL_PEQUENO_PRIMERO` | `AMBOS`

## Entregable

Un archivo en markdown, en español, un párrafo por línea, con: hallazgos clasificados BLOQUEANTE / MAYOR / MENOR / OBSERVACIÓN, cada uno con archivo y línea y por qué lo confirmas; una sección "completeness check" (qué buscaste en cada punto y qué encontraste); las ocho líneas `Q1:` a `Q8:` bajo un encabezado `PROPUESTA`; una lista ordenada de lo que hay que cambiar antes de escribir packer o kernels; y una última línea con el veredicto en el formato exacto que te corresponde.
