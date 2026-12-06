# Re-revision del punto 2 de Qwen4 (correcciones sobre 3ea2ff8 / HEAD 9f7fc33)

Alcance y ejecucion: lectura estatica sin shell (`NOSHELL=yes`) sobre el codigo y las pruebas del worktree frente a `audit/REVISION-qwen4-punto2-ghydrogen.md`; en `.tasky/agent/20261206-014243-review-agy-ghydrogen.precheck.md:14-18` el comando local salio con `EXIT=127` por ausencia de `.venv/bin/python`, mientras el brief reporta que el orquestador ejecuto el comando decisivo completo (`186 passed, 16 skipped`) y `tools/private_terms_check.py` con salida `0`.

(1) BLOQUEANTE `SUMS_SHA256` y `check_sums_pin`: corregido (`slotstream_spark/model/families/pack_qwen4.py:436,439-455,524-525`; `tests/t0/families/test_pack_qwen4_guard.py:106-136`). `SUMS_SHA256` hashea `third_party/qwen4-35b-a3b-metadata/SHA256SUMS`, `check_sums_pin` valida el pin contra la entrada `SHA256SUMS` en `SHA256SUMS.vendored`, `test_sums_pin_is_the_vendored_file` verifica ambos enlaces y se anadieron pruebas negativas para `SHA256SUMS` distinto y `SHA256SUMS.vendored` discrepante.

(2) MAYOR `test_np_quantizer_matches_the_canonical_quantizer`: corregido (`tests/t0/families/test_pack_qwen4_plan.py:145-159`), verificado estaticamente contra `slotstream_spark/model/families/quantize.py:9-32` y `slotstream_spark/model/families/pack_qwen4.py:610-615`. Convierte `w` a `torch.bfloat16`, invoca `quantize_affine_groups(t, 6, 64)` con su firma real y extrae vistas `uint8` y `uint16` antes de `np.array_equal` (queda pendiente de ejecucion en el contenedor AMD al requerir `torch`).

(3) MAYOR captura `CAP` en el CLI: corregido (`tools/amd/pack_qwen4.py:66-73,104-110`; `tests/t0/families/test_pack_qwen4_cli.py:93-130`). `check_out_dir(cap, args.checkpoint)` valida `CAP` antes que cualquier otro chequeo, `pack_qwen4.json` solo se escribe cuando `cap` y `cap_ok` son verdaderos, y las pruebas cubren el rechazo dentro del repo y del checkpoint sin crear directorios junto con la captura valida ante salida `75`.

(4a) MENOR `SafetensorsStreamWriter` y cierre de descriptores: corregido (`slotstream_spark/model/families/pack_qwen4.py:721-726,868-889,1108-1154`). `pack_residents` envuelve el escritor en `with writer:`, `__exit__` libera `self._fd` y marca `_closed = True` en cualquier excepcion, y `Slab.close` marca `self._closed = True` tras cerrar `self.fd`.

(4b) MENOR uso de `spec` frente a `QWEN4`: corregido (`slotstream_spark/model/families/pack_qwen4.py:1001,1017-1018,1241`; `slotstream_spark/model/families/pack_qwen4_verify.py:147,182-186`). `check_anchors` y `decode_record` usan `spec`, `pack()` pasa `spec=spec` a `check_anchors`, y `verify()` invoca `check_residents_header(header_map, spec)` sin la guarda `spec is QWEN4`, registrando el fallo siempre que `resident_file_keys(spec) == want_map`.

(4c) MENOR longitud por tensor antes de `reshape` y `ValueError` en `pack.json`: corregido (`slotstream_spark/model/families/pack_qwen4_verify.py:219-238`; `tools/amd/pack_qwen4.py:99-101`; `tests/t0/families/test_pack_qwen4_cli.py:176-192`). `verify()` valida `len(blob) == want_bytes` para `qwords`, `qscales` y `qbiases` antes de remodelar y registra `field: "length"` sin lanzar `ValueError`, y el CLI captura `(OSError, RuntimeError, ValueError)` devolviendo codigo `2` ante `pack.json` invalido.

(5) OBSERVACIONES aplicadas: corregido (`slotstream_spark/model/families/pack_qwen4.py:338,942,991,1223-1234`; `slotstream_spark/model/families/pack_qwen4_verify.py:35,98-104,287-296`; `tests/t0/families/test_pack_qwen4_pack.py:111-120`). `pack()` comprueba espacio libre antes de `out_dir.mkdir`, `verify()` solo exige `_REPORT_SLACK_BYTES`, la verificacion de `ngram.bin` compara el bloque completo y solo recorre filas si hay diferencia, y el sha256 lee `encoded` y `buffer` sin `.tobytes()`.

Errores nuevos: ninguno detectado en los archivos modificados; `test_np_quantizer_matches_the_canonical_quantizer` y `test_official_parser_reads_it` siguen saltandose en Mac por falta de `torch` y se mantienen para la ventana del contenedor AMD.

VEREDICTO_QWEN4_P2_R2: APROBAR
