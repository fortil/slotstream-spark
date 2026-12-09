DENIED TOOL_ERROR {"conversation_id":"9cf59241-25e5-4d4b-a624-cff53b4f37a2","step_index":11,"state":"ERROR","step_type":"tool","tool_name":"run_command","duration_seconds":0.80681,"tool_info":{"name":"run_command","parameters":{"CommandLi
VEREDICTO: APROBAR

Sin hallazgos críticos, mayores ni menores; todos los requisitos de la regla v2 y la consistencia del recómputo en el commit `47d40b3` quedan verificados.

1. [info] `tools/amd/gate_toolcall_qwen4.py:41-42` y `tools/amd/gate_toolcall_qwen4.py:450-451` — El umbral `thr = 2.0 * 0.0088 * max_abs_z` usa `FROZEN_SPREAD = 0.0088` local idéntico al valor congelado en `tests/t0/families/test_qwen4_engine_parity.py:281`.

2. [info] `tools/amd/gate_toolcall_qwen4.py:525-531` y `tools/amd/gate_toolcall_qwen4.py:604-607` — Una posición es decisiva únicamente si `margin > thr`, y la brecha graduada `gap = z1 - z_engine <= thr` se evalúa solo en divergencias o bifurcaciones no decisivas.

3. [info] `tools/amd/gate_toolcall_qwen4.py:524` y `tools/amd/gate_toolcall_qwen4.py:540-542` — Cero divergencias en nombre de función sin excepción en teacher-forced (`tf_name_divergence`), y rechazo directo en canal (ii) en `tools/amd/gate_toolcall_qwen4.py:565-566`, cubiertos en `tests/t0/families/test_qwen4_gate_toolcall_v2.py:100-103` y `tests/t0/families/test_qwen4_gate_toolcall_v2.py:246-249`.

4. [info] `tools/amd/gate_toolcall_qwen4.py:499-503` y `tools/amd/gate_toolcall_qwen4.py:533-536` — El pin de fuerza (`len(nv) - 2`) y la lectura de sonda se acotan exclusivamente a secuencias con al menos una divergencia en `name_value_positions`, y las secuencias sin divergencia pasan sin exigir cobertura de sonda según `tests/t0/families/test_qwen4_gate_toolcall_v2.py:118-123` y `tests/t0/families/test_qwen4_gate_toolcall_v2.py:342-345`.

5. [info] `tools/amd/gate_toolcall_qwen4.py:558-588` — El canal (ii) cierra todas sus condiciones: guarda asimétrica fail-closed ante vacío del motor contra valor no vacío del oráculo (`engine_empty_against_oracle_value`), sin claves faltantes ni extra, `kind == "value"`, toda clave en `wrong` de tipo `string`, valor del oráculo vacío `""`, valor del fixture no vacío y bloque del motor aprobando `check_fixtures` íntegro.

6. [info] `tools/amd/gate_toolcall_qwen4.py:629-646` — No existe tercer canal ni pase por re-puntuación; una fila free-run solo aprueba por `identity` (`row["ok"]`) o por `authority` (`_authority_channel`).

7. [info] `tools/amd/gate_toolcall_qwen4.py:640-646` — Las causas `precision` (`decisive` o `in_band is False`), `undecidable-reformulation` (no decisiva, en banda y divergencia conjunta frente al fixture) y `structural` (resto de fallos) siguen exactamente la regla y están cubiertas en `tests/t0/families/test_qwen4_gate_toolcall_v2.py:269-290`.

8. [info] `tools/amd/gate_toolcall_qwen4.py:421-447` y `tools/amd/gate_toolcall_qwen4.py:504-514` — Los rechazos fail-closed (`Refused`) cubren secuencia divergente ausente de la sonda, `sequences_sha256` ajeno, posición faltante y `z_engine` faltante en no decisivas, verificados en `tests/t0/families/test_qwen4_gate_toolcall_v2.py:126-148` y `tests/t0/families/test_qwen4_gate_toolcall_v2.py:331-339`.

9. [info] `db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/judge-v2/verdict.json:1-5` y `db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/judge-v2/toolcall-summary-v2.json:1-108` — El recómputo commiteado coincide exactamente con los datos de `probe/`: `FAIL` con `tf_decisive:off` (`tf-p07-off` pos 693 con margen `0.5` > umbral `0.451` en `probe-tf-p07-off.json` pos 692), `tf-p19-high` y `tf-p06-off` no decisivas en banda (`0.25 <= 0.352` y `0.375 <= 0.462`), `free` `high` en 21 de 21 (`free-p19-high` por `authority`) y `free-p20-off` en `FAIL` por `precision` (índice 26, pos 703 de `probe-free-p20-off.json`, margen `1.0` > umbral `0.44`).
