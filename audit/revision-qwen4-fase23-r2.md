# Revisión ronda 2 de Qwen4-35B-A3B, Fases 2 y 3 (turno k3.1)

Alcance y método: este informe cubre el turno de k3.1 en la ronda de confirmación y parte del informe de k3.1 de la ronda 1 (`audit/revision-qwen4-fase23.md`). Leí el registro ajustado, la spec, las dos suites, la crítica de GLM-5.4 de la ronda 1 y el código que cita cada afirmación. Recalculé con Python de biblioteca estándar, en un proceso aislado y sin importar `qwen4.py`, la clasificación de las 1.466 filas de `tensors.csv`, los residentes, los términos fijos, la tabla 5.2, las ventanas, la escalera y las cifras nuevas. No ejecuté pytest ni nada en GPU: la copia no tiene torch, jinja2 ni numpy. No usé git. No leí ningún informe de ronda 2 del otro revisor.

## Hallazgos

**BLOQUEANTE: ninguno.** Las cifras que el brief pide recalcular son exactas: 3.041.716.480 B de residentes, 10 240 764 160 B de términos fijos y 50,04 GiB de necesidad con 23,96 libres. Ningún hallazgo toca la geometría, el pin ni la viabilidad de la política 8/6 con la tabla residente a 6 bits.

**MAYOR 1: la regla del pliegue de normas escribe la misma operación que prohíbe.** `db/records/decisions/familias-qwen4-spec.md:42` prescribe "`(1 + w).float()` for the torch paths". Con `w` en bf16, `1 + w` se calcula en bf16 (un escalar de Python no promueve el dtype) y el `.float()` llega después del redondeo. Es justo el pliegue en bf16 que la frase siguiente prohíbe. El camino oficial calcula `1.0 + self.weight.float()` (`third_party/transformers-5.26.0-qwen4_moe/transformers-v5.26.0-modeling_qwen4_moe.py:95`) e inicializa esos pesos en cero (`:1019-1021`), así que los `w` entrenados están cerca de 0. En bf16, `1 + w` tiene un paso de 2^-7 cerca de 1, lo que da un error relativo de hasta 0,39 % en la escala de cada norma ordinaria. La golden prevista en la sección 12 (`:179`, "fail with the other convention") distingue `w` de `1 + w`, pero no distingue `1 + w` en fp32 de `1 + w` en bf16. Corrección: escribir `1.0 + w.float()` y añadir una golden cuya tolerancia falle con el pliegue en bf16. `w.float()` para los kernels vendorizados ya está bien (`slotstream_spark/kernels/vendored.py:6-7,47-49`).

**MAYOR 2: el modo generación del oráculo supone que la tabla se lee del disco, y el código vendorizado no lo establece.** `familias-qwen4-spec.md:162` dice "the n-gram rows read from disk, as the official modeling does when it leaves the table out of the device map" y presupuesta 77,26 GiB. El modelado solo saca el peso del `device_map` (`modeling_qwen4_moe.py:1005-1008`). Después hace el gather en el dispositivo del propio peso: CPU si quedó fuera, o `None` si está en `meta` con offload (`:903-908`). Dónde vive ese peso lo decide el cargador de transformers 5.26.0, que no está vendorizado. En este host UMA, una copia de la tabla bf16 en RAM son 40.960.917.504 B (38,15 GiB) en la misma memoria física: 65,26 + 38,15 GiB no caben bajo ningún MemAvailable registrado. Además, los 77,26 GiB solo suman pesos y suelo: faltan KV, estados GDN, activaciones, asignador y contexto HIP del oráculo. Hay que escribirlo como supuesto que se mide en la primera ventana (memoria con la tabla abierta), con un plan B barato: un lector de filas sobre los shards en memmap dentro del contenedor del oráculo. También hace falta un preflight fail-closed que sume el runtime medido. Sin esto, la decisión R2Q4 descansa en una cifra que puede quedarse 38 GiB corta.

**MENOR 1: "725 small GEMV calls" son 645, un error que introdujo la corrección.** `familias-qwen4-spec.md:143` dice "725 … 415 affine projections … and 230 bf16 gates", pero 415 + 230 = 645. Lo recalculé desde `tensors.csv`: hay 416 tensores afines 2-D, 415 sin el embedding. Los 230 tensores bf16 2-D son 40 routers, 40 `shared_expert_gate`, 30 `in_proj_a`, 30 `in_proj_b`, 10 `index_qk_proj` y 80 `block_inject_weight`. Las 80 compuertas pasaron de afines a bf16, así que el total sigue en 645 como en la primera versión; 725 las cuenta dos veces. La misma línea lo repite en "3.04 GB over 725 smaller calls".

**MENOR 2: los bytes por token incluyen el embedding entero, que el decode no lee.** La misma línea `:143` cuenta 3.859.607.424 B, que incluyen `embed_tokens` empaquetado (540.344.320 B), aunque el decode lee una fila y la propia frase saca el lookup del conteo de llamadas. Sin él quedan 3.319.263.104 B (3,09 GiB): un piso de 13,6 ms y 74 tok/s a 244,5 GB/s, frente a 15,8 ms y 63 tok/s. El error ya estaba en la ronda 1 y ningún revisor lo vio, yo tampoco. Ahora la frase se contradice a sí misma.

**MENOR 3: 70.075.214.150 B cuenta los 35 int64 a 2 B cada uno.** `familias-qwen4-spec.md:162` copia la cifra de GLM (`audit/critica-qwen4-fase23-glm.md:19`). El modelo de texto sin la tabla tiene 35.037.607.040 parámetros bf16, que son 70.075.214.080 B. Con los tres buffers int64 (280 B) son 70.075.214.360 B. La cifra escrita sale de 55.518.065.827 × 2 − 40.960.917.504, es decir, int64 a 2 B. En GiB no cambia nada: 65,26 y 77,26 son correctos, y el 65,27 de GLM era un redondeo.

**MENOR 4: la línea base ya incluía al vecino, y la lectura de 76,5 GiB no tiene registro.** `:162` contrapone "86.7 GiB at the 2026-12-02 baseline" con "76.5 GiB … with the neighbor service running". Pero los 86,7 GiB se midieron con el servicio vecino restante en marcha, en el Escenario C, y DM12 decide mantenerlo de forma permanente (`db/records/decisions/familias-dm6-dm12-coexistence.md:3,8-9`). Por eso "a window without the neighbor" (`:208`) pide pausar un servicio que DM12 decidió no pausar. La diferencia de 10,2 GiB se debe a la carga del vecino o a otra cosa, no a su presencia. La lectura de 76,5 GiB a las 22:22 solo aparece en este registro: ni `db/log.md` ni ninguna medición de la copia la contiene.

**MENOR 5: la primera mitad del gate de tool-calling no necesita que el oráculo genere.** `:187` pone "oracle in generation mode" como condición de todo el gate, y `:162` justifica el modo generación "for the tool-calling gates". En Step, la concordancia greedy media se midió teacher-forced sobre el arnés capa a capa (`db/records/measurements/familias-step-h3-s07-tools.md:6,8`). Solo la comprobación free-run de DM7_3 exige que el bf16 genere (`db/records/decisions/familias-dm7-step-weights-v3.md:5,10`). Limitar el modo generación a esa mitad recorta su tiempo y su riesgo de memoria.

**MENOR 6: la regla de la escalera tiene tres huecos.** (a) `:97` pide añadir ventanas "until it is narrower than half the bar", es decir, la anchura, mientras `:98` calcula los tokens para que la semianchura baje de la mitad. Recalculado: por semianchura hacen falta 190.247 a 502.370 tokens; por anchura, 760.416 a 2.007.974. (b) No hay decisión terminal para un intervalo que alcanza esa anchura y aún cruza la barra. (c) El corpus de código de Step tiene 65.504 tokens (`familias-step-h3-s07-tools.md:21`), donde la propia `:98` da semianchuras de 0,26 a 0,42 %, iguales o mayores que la barra de 0,3 %. La regla no dice de dónde salen más ventanas de código.

**MENOR 7: "only matter between 45.27 and 50.04 GiB usable" contradice la sección 5.2.** Así lo dice `:90`. Pero la propia `:80` y `tests/t0/families/test_qwen4_spec.py:397-403` muestran que las tablas de 4 bits dan 18 o 19 chunks frente a 14 a 40 GiB. Entre 21,27 y 26,03 GiB utilizables solo ellas arrancan un pool (umbrales de un chunk recalculados: 21,266 GiB para 4 bits g64, 22,459 para g32 y 26,035 para 6 bits). La frase hereda la OBSERVACIÓN 1 de GLM.

**MENOR 8: a la lista del preflight le faltan el pool de capa transitorio y los transitorios de carga.** `:139` enumera los componentes, pero no el término que el preflight de Step sí lleva: dos pools de capa más 400 MiB de staging (`slotstream_spark/runtime/step37_engine.py:79`). Para Qwen4 serían 2 × 256 × 2.555.904 = 1.308.622.848 B si el motor copia ese prefill. Si el embedding sigue la convención de Step, `affine_ref.dequant` materializa tensores fp32 de [248.320 × 2048] (`slotstream_spark/kernels/affine_ref.py:72-80`, vía `step37_engine.py:96-98`). Con cinco vivos en la suma final, eso son 10 171 187 200 B de transitorio al cargar.

**OBSERVACIÓN 1: cita de las máscaras del QSA.** La carga de la query va de la línea 101 a la 108 de `qsa.py`, pero la máscara está en `:106`, no en la 104 que citan el registro (`:47`) y el brief. También van enmascarados la carga de la compuerta (`:213`) y los stores de salida y split-K (`:223,238,243`). Con eso, `max(16, ...)` en `:682` y `:787` es suficiente.

**OBSERVACIÓN 2: `tl.dot` con una dimensión no reductora menor que 16 ya corrió en gfx1151.** El kernel de decode del indexer construye una query de `DECODE_QUERY_LEN_PADDED × NUM_HEADS_PADDED` columnas, que son 1 × 4 en decode (`qsa_indexer.py:37-38,58`), y la multiplica con `tl.dot(keys, query)` (`:90`). Ese camino lo ejecuta `test_qsa_decode_vs_reference` (`tests/t0/test_vendored_ops.py:194-206`), que pasó en la batería H1.3 con Triton 3.8.0 en gfx1151 (`db/records/measurements/familias-step-h13-amd-suite.md:4,6,20-21`). Es evidencia directa a favor de que M = 8 compila, y el registro no la usa (`:47,205`).

**OBSERVACIÓN 3: la frase de las tablas RoPE mezcla escalas.** `:46` da 134.217.728 B por capa a 1M posiciones y 41.943.040 B a 32K, que es el total de las 10 capas (4.194.304 B por capa). La tabla es `cos_sin` [max_ctx, 64] en bf16, 128 B por posición (`slotstream_spark/kernels/vendored.py:141-144`). Las cifras son correctas; conviene decir "por capa" y "en 10 capas".

**OBSERVACIÓN 4: la redacción "multiply by `1 + w`" puede inducir el error que corrige.** Aparece en `:42` y en `slotstream_spark/model/families/qwen4.py:22-24`. `reference_torch.rmsnorm` multiplica por el peso que recibe (`slotstream_spark/model/reference_torch.py:30-38`, `o * w.float()`), y ese peso tiene que llegar ya plegado. Mejor: "multiply by the weight they receive, which must be `1 + w`".

**OBSERVACIÓN 5: dos aserciones de las pruebas nuevas prueban menos de lo que dicen.** `tests/t0/families/test_qwen4_spec.py:133` solo afirma que 32.768 < 1.048.576 y no prueba nada sobre cómo se dimensionan las cachés. Los casos negativos de `:184-187` no usan `match=`, aunque `ExpertRecordLayout` falla por la razón buscada (`slotstream_spark/model/spec.py:31-34`). Todos los literales que las pruebas nuevas buscan por texto existen en los archivos citados: modelado `:95,117,686,698,701-702,718-723,982,1008,1357,1408,1497,1518`; configuración `:164`; `config.json:9,13,19,88`; `generation_config.json:2-11`; `README-tokenizer.md:48-50`; `encoding_qwen4.py:203`; `chat_template.jinja:115`; `tokenizer_config.json:4-21`. Son 13 + 4 = 17 funciones de prueba, sin parametrizar.

**OBSERVACIÓN 6: el registro no dice dónde corre la escalera.** La sección 11 la pone en la primera ventana del host (`:168`), antes del motor (paso 3). El precedente es el arnés capa a capa con cuantización en vuelo (`familias-step-h3-s07-tools.md:3,6`), que sirve, pero hay que decirlo. Siguen abiertos, como obligación escrita, el warm-up y el percentil del decode y las repeticiones del TTFT (`:188,190`).

**OBSERVACIÓN 7: `topk_stable` también limita el contexto.** Admite filas de hasta 65.536 columnas, lo que cubre 262.144 posiciones (`slotstream_spark/kernels/topk_stable.py:21`). La trampa de los 262.144 de la sección 3 (`:39`) no lo menciona. Solo importa si la ventana configurada pasa de ese límite.

## Recálculo de lo que cambió

Clasificación independiente de las 1.466 filas, por sufijos y por dtype para los buffers: 2.782.920.704 parámetros afines en 416 tensores; 42.431.616 bf16 en 475; 32.212.254.720 de expertos en 80; 20.480.458.752 de tabla en 128; 35 valores de buffer en 3 tensores (280 B); 1.305.196.016 excluidos en 364. Hay 82 `block_inject_weight`: 80 del texto y 2 de `mtp.` (`tensors.csv:1442,1453`); el mezclador final no tiene ninguno (`:4-6`).

Residentes: 2.782.920.704 × 17/16 = 2.956.853.248 B, más 2 × 42.431.616 = 84.863.232 B, dan 3.041.716.480 B, exactamente 2.457.600 B más que en la primera versión. Términos fijos: 3.041.716.480 + 62.914.560 + 1.622.016 + 671.088.640 + 20.971.520 + 6.442.450.944 = 10 240 764 160 B, es decir, 9,537455 GiB. Coinciden con `familias-qwen4-spec.md:68,110-111` y `test_qwen4_spec.py:342,364,378`.

Tabla 5.2, necesidad y holgura en GiB: bf16/6 72,685282 y 1,314718; 8/6 54,803488 y 19,196512; 6/6 50,035010 y 23,964990 (53.724.682.496 B); 4g32/6 46,458651 y 27,541349; 4g64/6 45,266531 y 28,733469; 6/8 57,035010 y 16,964990; 8/8 61,803488 y 12,196512. Las siete filas de `:72-78` son correctas con dos decimales, y la holgura bf16 de 1.411.667.712 B de `test_qwen4_spec.py:395` también.

Ventanas recalculadas: a 40 GiB, 14, 18 y 19 chunks; a 26 GiB, 0, 4 y 5; a 24 GiB, 2 y 3; a 21 y 14 GiB, 0; bf16 a 60 GiB, 12. Streaming con caché de 2 GiB: mínimo 12,537 GiB; 14 chunks a 26 GiB (necesidad 25,537) y 2 a 14 GiB (13,537). Ahorros: 3,576359 GiB para 4 bits g32 y 4,768478 para g64. Artefacto: 45.854.546.456 B, es decir, 42,705 GiB. Todo coincide con `:80,90,102,133` y con las pruebas.

Escalera: las semianchuras de la tarjeta (0,0012, 0,0016 y 0,00195 nats, de `third_party/qwen38-flash-next-metadata/MODEL_CARD.md:80-82`) escalan a 0,256 %, 0,341 % y 0,416 % con 65.504 tokens. Bajar de 0,05 % exige 1.710.509 a 4.516.814 tokens. Los costes de +0,0128 y +0,1872 nats son 1,288 % y 20,587 % de PPL. Coincide con `:85,98`, salvo la ambigüedad de MENOR 6.

Cifras nuevas con error: 725 llamadas en lugar de 645 (MENOR 1), y 70.075.214.150 B en lugar de 70.075.214.080 o 70.075.214.360 B (MENOR 3). Los 476.774.400 B del embedding son correctos: 1.017.118.720 − 540.344.320.

## Estado de los ajustes de la ronda 1

k3.1, MAYOR de normas: aplicado en `:42` y en `qwen4.py:362-366,482-484`, pero con la expresión equivocada (MAYOR 1 de esta ronda).

k3.1, MAYOR de acumulación MoE: aplicado en `:43` y en `test_qwen4_spec.py:211-214`. No se congela la desviación de antemano: se mide contra el oráculo bf16 y la acotan los gates de PPL y routing. Lo acepto.

k3.1, MAYOR del loader y `NgramSource`: aplicado en `:151,157,167`.

k3.1, MAYOR de la tarjeta MLX: aplicado en `:85`. Lo verifiqué en `MODEL_CARD.md:89,93-101`: el build mixto pasa a 8 bits los tres grupos no expertos, la tabla no está entre ellos, y 106,2 − 103,8 = 2,4 GB solo cuadra con la tabla a 4 bits.

k3.1, MAYOR de la lista bf16: aplicado en `qwen4.py:114-126,199-200`, `:110-111` y `test_qwen4_spec.py:351-356`, con las cifras correctas.

k3.1, MAYOR de la estadística de la escalera: aplicado en `:94-98`, con los huecos de MENOR 6.

k3.1, MAYOR de los gates de Step: aplicado en `:178-191`. Quedan como obligación escrita el percentil del decode y las repeticiones del TTFT (OBSERVACIÓN 6).

k3.1, MAYOR de las pruebas: aplicado. Hay nombres honestos, el docstring dice qué no corre (`test_qwen4_spec.py:1-12`), los literales están atados al modelado por texto y hay casos negativos.

k3.1, MAYOR de `preserve_thinking`: aplicado en `:27,48,56,58`, `qwen4.py:366,486` y `test_qwen4_spec.py:305-307`.

k3.1, MENORES: los 4,8 GiB pasan a 3,58 (`:90,199`); los 280 B van al margen de runtime (`:68`); la cuenta de 15 pruebas, ahora 17, en `:218`; el solapamiento con la capa 0 en `:86`, verificado en `modeling_qwen4_moe.py:1547-1554`. Todo aplicado.

## Hallazgos de GLM-5.4 (ronda 1) contra el código

MAYOR 1 de GLM (lectura de la tarjeta): CONFIRMADO en `MODEL_CARD.md:82,89,101`; quedó bien aplicado en `:85`.

MAYOR 2 de GLM (la escalera no cierra la decisión): CONFIRMADO. Mis semianchuras, 0,256 a 0,416 % con 65.504 tokens y 1,71 a 4,52 millones de tokens para bajar de 0,05 %, reproducen las suyas.

MAYOR 3 de GLM (no hay kernel de expertos a 8 bits): CONFIRMADO. El pool solo decodifica el flujo de 6 bits (`slotstream_spark/kernels/moe_gemv_affine.py:177,194`, `fused_moe6_affine.py:45`), mientras que el GEMM denso sí admite 8 bits (`gemm_affine.py:123-126`). "Uno o dos días" es una estimación que no se puede verificar.

MAYOR 4 de GLM (el oráculo necesita modo generación): PARCIAL. El free-run de DM7_3 sí lo exige (`familias-dm7-step-weights-v3.md:5,10`). La concordancia greedy, en cambio, se midió teacher-forced en Step (`familias-step-h3-s07-tools.md:6,8`). La cifra de bytes trata los int64 como si ocuparan 2 B, y "filas leídas bajo demanda" no lo establece el modelado (`modeling_qwen4_moe.py:903-908,1005-1008`).

MAYOR 5 de GLM (pliegue de normas): CONFIRMADO en `reference_torch.py:30-38`, `vendored.py:6-7,47-49`, `loader.py:162-167` y el modelado `:95,117`. Un matiz: para los kernels vendorizados no hay que sumar 1, porque lo suman ellos.

MAYOR 6 de GLM (faltan tres gates de Step): CONFIRMADO en `familias-step-h3-pack.md:36-47`, `familias-step-h3-workloads.md:10,20` y `familias-step-h4-serving.md:7`. Aplicado en `:178,181,182,189`.

MENORES 1 a 11, 13 y 14 de GLM: CONFIRMADOS contra las líneas que citan; los verifiqué uno por uno, entre otros `modeling_qwen4_moe.py:1439-1441,1497`, `config.json:19`, `generation_config.json:3,9-11`, `sampler.py:37-39`, `layers.py:53-54,343-347`, `step37_engine.py:96-98`, `rows.py:12-18,29-30`, `vendored.py:126-144`, `workloads.md:41`, `spike.md:43,53,71` y `h4-serving.md:11`. Todos están aplicados, con dos salvedades: el MENOR 11 dejó el error de las 725 llamadas, y `familias-qwen4-reuse.md:63` ya está corregido.

MENOR 12 de GLM (tile del QSA): el núcleo está CONFIRMADO (`qsa.py:681-682,786-787,168,184`). El apoyo NO SE SOSTIENE: `qsa_indexer.py:39-40` rellena a 16 la dimensión de reducción (`BLOCK_D`, sobre `HEAD_DIM`), no las cabezas, que solo se rellenan a potencia de dos (`:38`).

OBSERVACIÓN 1 de GLM (los 4 bits solo importan entre 46,46 y 50,03 GiB): PARCIAL. Lo contradicen su propia respuesta a Q3 y el recálculo (MENOR 7).

Completeness check de GLM, "Leí las 23 pruebas" (`critica-qwen4-fase23-glm.md:69`): no se sostiene; había 15.

## Etiquetas de Q6 y Q7

Q6: la resolución de `:204` y de la sección 8 (`:139`) es correcta: los 6 GiB sirven para sensibilidad y nada se congela sin medir. Con 12 GiB, la necesidad 6/6 seguiría en 56,04 GiB, bajo 74. Etiqueta que hay que dejar escrita: `PLACEHOLDER_OK_MEDIR_ANTES_DE_CONGELAR`, añadiendo a la lista los términos de MENOR 8.

Q7: los dos hechos de `:205` son ciertos, pero "unknown" ignora la evidencia de H1.3 (OBSERVACIÓN 2). El riesgo de compilación es bajo, el de corrección es nulo por las máscaras y el rendimiento lo mide el gate GPU. Etiqueta: `RIESGO_BAJO`, manteniendo la paridad a 16 cabezas antes de cualquier throughput.

## completeness check

**A, aplicación de los ajustes.** Comprobé, contra el registro, la spec y las pruebas, cada MAYOR de mi informe de la ronda 1 y cada hallazgo de GLM, y volví al código de cada cita. Recalculé desde `tensors.csv` y desde fórmulas la clasificación, los residentes, los términos fijos, las siete filas de 5.2, las ventanas, los umbrales, el streaming, el artefacto, los bytes y milisegundos por token, la escalera y el oráculo, y cotejé cada literal nuevo de las pruebas con su archivo. Encontré bien aplicadas todas las cifras pedidas. Hay tres errores introducidos por la corrección: la expresión del pliegue, las 725 llamadas y los bytes del oráculo. Hay uno anterior que ahora se contradice: el embedding dentro de los bytes por token.

**B, etiquetas.** Leí el kernel QSA entero en lo que toca a `BLOCK_M`, las máscaras y los dos sitios de lanzamiento; el indexer en decode y prefill; el adaptador vendorizado y su test; y el registro H1.3 con su versión de Triton. Para Q6 revisé la sección 8 y el preflight de Step. Q6 queda en `PLACEHOLDER_OK_MEDIR_ANTES_DE_CONGELAR` y Q7 en `RIESGO_BAJO`, con su evidencia.

**C, decisiones nuevas.** Para el embedding leí `step37_engine.py`, `affine_ref.py` y `rows.py` y recalculé el impacto en las 5.2 y en las ventanas. Para el oráculo leí DM12, DM7_3, S0.7, H4 y el modelado del PLE. Para la escalera recalculé semianchuras y tokens. Voto en PROPUESTA.

**D, lo nuevo.** Releí las secciones 3, 5.3, 5.4, 10, 12 y 14 y las dos pruebas nuevas buscando cifras, citas y reglas que no cuadren. De ahí salen MAYOR 1 y 2, los MENORES 1 a 8 y las observaciones. No pude verificar la lectura de 76,5 GiB, el comportamiento real del cargador de transformers 5.26.0 con `_no_placement_params`, la ejecución de las pruebas ni Triton en GPU.

## PROPUESTA

R2Q1: `PLACEHOLDER_OK_MEDIR_ANTES_DE_CONGELAR`. La resolución de `familias-qwen4-spec.md:139,204` es correcta: con 6 GiB la necesidad es 50,04 GiB y con 12 sería 56,04, bajo 74. A la lista del preflight le falta el pool de capa con su staging, que el de Step sí cuenta (`slotstream_spark/runtime/step37_engine.py:79`), y los transitorios de carga.

R2Q2: `RIESGO_BAJO`. `third_party/vendor/vllm-187a0eb9/qwen4_exp_ops/qsa.py:681-682,786-787` baja `BLOCK_M` a 8 y lo pasa a `tl.dot` (`:168,184`). Pero el `tl.dot` del indexer en decode, con dimensión no reductora 4 (`qsa_indexer.py:37-38,58,90`), ya compiló y pasó en gfx1151 con Triton 3.8.0 (`familias-step-h13-amd-suite.md:4,6,20-21`). Si M = 8 fallara, `max(16, ...)` es seguro porque todas las cargas y stores van enmascarados (`qsa.py:106,203,213,223,238,243`). Se mantiene la paridad GPU a 16 cabezas antes de medir throughput.

R2Q3: `OTRA` (BF16_CRUDO_EN_EL_ARTEFACTO). Propongo guardar `embed_tokens` en bf16 crudo del checkpoint, añadiéndolo a `_RAW_BF16_SUFFIXES`. Ocupa en memoria los mismos 476.774.400 B que la convención de Step, pero contados dentro de `resident_bytes()`: 3.518.490.880 B, términos fijos de 10 717 538 560 B, y 6/6 en 50,48 GiB con 23,52 libres, con los 25 chunks intactos. No necesita kernel, evita el redondeo a 8 bits del embedding y evita el transitorio fp32 de unos 10 GB al cargar (`slotstream_spark/kernels/affine_ref.py:72-80`). Cuesta 476.774.400 B más en disco. Si se prefiere copiar a Step, `BF16_AL_CARGAR_COMO_STEP` vale con la misma cifra más ese transitorio en el preflight.

R2Q4: `GENERACION_CUANDO_HAYA_MEMORIA`. Solo para la mitad free-run del gate: la concordancia greedy se mide teacher-forced en modo scoring, como en S0.7 (`familias-step-h3-s07-tools.md:6,8`). Debe correr con un preflight fail-closed que sume a los 70.075.214.360 B de pesos el runtime medido del oráculo y la residencia real de la tabla (MAYOR 2). La línea base de 86,7 GiB ya incluía al vecino (`familias-dm6-dm12-coexistence.md:8-9`), así que esperar una ventana sin vecino exige pausar un servicio que DM12 mantiene. Quitar el modo generación eliminaría el control free-run contra bf16 que exige DM7_3 (`familias-dm7-step-weights-v3.md:5,10`).

R2Q5: `0_3_PCT_CON_LA_REGLA_ESCRITA`. Una barra de 0,1 % exige 1,71 a 4,52 millones de tokens por corpus, recalculado desde `third_party/qwen38-flash-next-metadata/MODEL_CARD.md:80-82`. 0,3 % se resuelve con 190.247 a 502.370 tokens, leyendo "half the bar" como semianchura. La regla necesita tres precisiones (MENOR 6): semianchura y no anchura, rechazo del peldaño si sigue cruzando la barra al llegar a la anchura objetivo, y un corpus de código dimensionado desde el inicio con su fuente de ampliación.

R2Q6: `FALTAN_O_ESTAN_MAL`. Falta corregir: (1) `(1 + w).float()` por `1.0 + w.float()` en `:42`; (2) el supuesto de la tabla en disco y el runtime del oráculo en `:162`; (3) 645 llamadas y bytes por token sin el embedding en `:143`; (4) 70.075.214.080 o 70.075.214.360 B en `:162`; (5) la línea base con vecino y la falta de registro de los 76,5 GiB en `:162`; (6) el modo generación solo para el free-run en `:162,187`; (7) la regla de la escalera en `:97-98`; (8) "only matter" en `:90`; (9) el pool de capa y el staging en `:139`. Residentes, términos fijos, tabla 5.2, compuertas en bf16, campos nuevos y pruebas nuevas están bien aplicados.

## Lo que todavía hay que cambiar, en orden

1. En `familias-qwen4-spec.md:42`, escribir `1.0 + w.float()` (o `w.float() + 1`) para los caminos torch. Añadir a la sección 12 una golden por clase de norma ordinaria cuya tolerancia falle con el pliegue hecho en bf16, y aclarar en `:42` y en `qwen4.py:22-24` que esos consumidores multiplican por el peso que reciben.

2. En `:162`, marcar como supuesto que la tabla se queda en disco y medirlo en la primera ventana (memoria con la tabla abierta). Escribir el plan B: un lector de filas sobre los shards en memmap en el contenedor del oráculo. Sumar el runtime medido del oráculo a un preflight fail-closed, corregir los bytes a 70.075.214.080 B (bf16) o 70.075.214.360 B (con buffers), decir que los 86,7 GiB incluían al vecino y citar la captura de los 76,5 GiB o retirar la cifra.

3. En `:162` y `:187`, limitar el modo generación al free-run. El gate normalizado de concordancia greedy corre teacher-forced en modo scoring, como en S0.7.

4. En `:143`, poner 645 llamadas y, o bien sacar el embedding de los bytes (3.319.263.104 B, 13,6 ms, 74 tok/s), o bien decir por qué se cuenta.

5. En `:97-98`, definir la semianchura, añadir la decisión terminal (rechazar el peldaño) y fijar el tamaño inicial y la fuente de ampliación del corpus de código.

6. En `:90`, sustituir "only matter between 45.27 and 50.04" por algo como: "decide la residencia completa entre 45,27 y 50,04 GiB y da más chunks por debajo; entre 21,27 y 26,03 GiB solo arrancan las tablas de 4 bits".

7. En `:139`, añadir el pool de capa transitorio con su staging y los transitorios de carga. En `:46`, decir "por capa" y "en 10 capas"; en `:47`, citar la máscara en `qsa.py:106`.

8. En la sección 13, dejar escritas las etiquetas `PLACEHOLDER_OK_MEDIR_ANTES_DE_CONGELAR` y `RIESGO_BAJO`, con la evidencia de H1.3 para Q7, y registrar los votos de las tres decisiones nuevas.

9. Si se adopta el embedding en bf16 crudo, añadir `embed_tokens.weight` a `_RAW_BF16_SUFFIXES` y a `raw_bf16_parameters()`. Actualizar `test_qwen4_spec.py:342,351-353,364,378,380,395,399`: 550.990.976 parámetros bf16 en 476 tensores, 2.274.361.344 afines en 415, 3.518.490.880 B de residentes, 10 717 538 560 B de términos fijos, 54.201.456.896 B de necesidad, 934.893.312 B de holgura bf16 y 11 chunks con la tabla bf16 a 60 GiB. Actualizar también las secciones 5.2, 5.4, 6 y 7: 50,48 y 23,52 GiB, 0,87 GiB y 43,15 GiB de artefacto.

VEREDICTO_FASES_23_R2: APROBAR_CON_AJUSTES