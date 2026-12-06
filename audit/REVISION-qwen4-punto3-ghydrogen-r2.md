Re-revision del punto 3 de la build de Qwen4 sobre el commit `0e0b6ef` (correcciones a `ad99c7c`), auditada en contexto limpio bajo `NOSHELL=yes` usando el precheck de `0e0b6ef` (`EXIT=0` en el comando decisivo completo, suite reportada de 369 aprobadas y 23 omitidas, y `private_terms_check.py` en 0). Se verificaron los 12 hallazgos originales uno a uno contra el codigo corregido y se revisaron posibles regresiones en las rutas modificadas (con las pruebas de `torch` y `transformers` 5.26.0 auditadas por lectura estatica de linea a linea).

(1) BLOQUEANTE - corregido (`tools/amd/oracle_qwen4.py:165-193`): en `--table rows`, `_dump` asigna `model.model.layers[spec.ple_layer].ple.ple_embedding.ngram_embedding = gather` (`:193`), preservando los tres buffers persistentes del hasher en `ple_embedding` y su `forward(input_ids, cache, **kwargs)`, mientras `RowGather.weight` permanece con `persistent=False` (`:173-176`).

(2) BLOQUEANTE - corregido (`tools/amd/oracle_qwen4.py:194-195,218`): tras `model.to_empty(device="cpu")`, `_dump` ejecuta `model.to(dtype)` (`:195`), aplicando `bfloat16` o `float32` a parametros y buffers flotantes sin alterar los buffers enteros `int64`, y `state[name].copy_(...)` (`:218`) convierte cada arreglo cargado al `dtype` del destino.

(3) BLOQUEANTE - corregido (`tools/amd/oracle_qwen4.py:199-208`): despues de `to_empty` y `to(dtype)`, `_dump` recorre los modulos rotary con `inv_freq` y `compute_default_rope_parameters` o `compute_axial_rope_parameters`, recalcula `(inv_freq, attention_scaling)` desde `module.config` y rellena `inv_freq` y `original_inv_freq` bajo `torch.no_grad()`.

(4) BLOQUEANTE - corregido (`tools/amd/oracle_qwen4.py:283-286`): en `teacher_forced`, `_dump` apila `hidden = np.stack([h[0] for h in captured["hidden"]], axis=0)` con forma `(L, T, hc*H)` (`:283`) y entrega `mixer = captured["mixer"][0].astype(np.float32)` con forma `(T, H)` (`:286`), compatibles con `qwen4_parity.load_dump`.

(5) BLOQUEANTE - corregido (`tools/amd/oracle_qwen4.py:237-257,288-290`): los hooks solo se registran cuando `args.mode == "teacher_forced"` (`:237-241`), el bucle `incremental` concatena `out.logits.detach().to(torch.float32).numpy()[0]` por cada token posterior al prefijo en `(len(ids) - prefix, V)` (`:249-257`) y `write_dump` recibe unicamente `logits` (`:290`).

(6) MAYOR - corregido (`tests/t0/families/test_qwen4_oracle_tiny.py:70`): `test_strict_state_dict_load` llama `model.load_state_dict(state, strict=True, assign=True)` sobre el modelo construido en `meta`.

(7) MAYOR - corregido (`tests/t0/families/test_qwen4_oracle_tiny.py:155-180`): `test_norm_modules_match_the_reference` redondea `raw` y `raw8` a `bf16` mediante `ops.bf16_values(_bits(...))` antes de cargarlos en `Qwen4MoeTextRMSNorm` y `Qwen4MoeTextRMSNormGated` (`:155,159,166,172,174`), y pasa `raw8` sin plegar a `ops.rms_norm_gated` (`:179`).

(8) MAYOR - corregido (`tests/t0/families/test_qwen4_oracle_tiny.py:217-220`): `test_gdn_kernels_match_the_recurrent_rule` pasa `q[0]`, `k[0]` y `v[0]` directamente en formato `[T, H, D]` sin `np.swapaxes`.

(9) MAYOR - corregido (`tests/t0/families/test_qwen4_oracle_tiny.py:244-254`): `test_official_selection_and_ngram_ids` invoca `transformers.masking_utils.create_compression_mask(config=config, inputs_embeds=torch.zeros((1, t, config.hidden_size)), attention_mask=None)` para validar la suposicion A4 contra la implementacion real de `transformers` 5.26.0.

(10) MENOR - corregido (`tools/amd/oracle_qwen4.py:146-163`): `_dump` valida `--out` no vacio (`:146-148`), captura `ValueError` de `read_ids` y `parse_control` con salida 2 (`:149-154`) y valida `--prefix` (`:155-161`) antes de abrir el artefacto con `Qwen4RefWeights.open` (`:162`).

(11) MENOR - corregido (`tests/t0/families/test_qwen4_oracle_map.py:19,122`, `tests/t0/families/test_qwen4_ref_engine.py:60-68`): `test_qwen4_oracle_map.py` importa `Qwen4RefWeights` desde `slotstream_spark.model.families.qwen4_ref_weights` (`:19`), y `test_qwen4_ref_engine.py` cierra `art["_weights"]` al terminar el modulo mediante `_close_shared_weights` (`:60-68`).

(12) MENOR - corregido (`slotstream_spark/model/families/qwen4_ref_engine.py:123-140`, `slotstream_spark/model/families/qwen4_ref_ops.py:38-39`): `Qwen4RefEngine.reset` elimina la inicializacion duplicada de `self._ple_ctx`, y `affine_values` valida `group_size <= 0 or k % group_size` antes de calcular `g = k // group_size` (`:38-39`).

Errores nuevos introducidos por la correccion: ninguno detectado en la inspeccion de los archivos corregidos.

VEREDICTO_QWEN4_P3_R2: APROBAR
