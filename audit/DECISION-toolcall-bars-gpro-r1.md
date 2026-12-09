VEREDICTO: SONDA_PRIMERO

### (1) ¿Es correcta la barra congelada para producción o debe enmendarse?

La barra congelada sin calificador (`0` divergencias nombre/valor sobre todas las posiciones teacher-forced y `21/21` igualdad exacta free-run) **no es una barra de producción bien planteada** para un motor de precisión reducida —ni siquiera para una comparación `bf16` contra `fp32` sin cuantización de pesos (`o_top1 = 0.9449`, 5.5% de volteos en `slotstream_spark/config/numeric_contract.toml`, y `top1_all = 0.75` en routing libre en el registro DR2 v2).

La evidencia en la captura actual (`db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/toolcall-summary.json`) apunta a empates en argumentos subespecificados, no a degradación por cuantización:
- **Teacher-forced (TF)**: `0` divergencias en nombres de función (`42/42`), acuerdo global `0.9956` (`high`) y `0.9947` (`off`) frente a `0.95`. Las 3 divergencias `name_value` caen exactamente en el **primer token** de un valor con múltiples formulaciones válidas: `tf-p06-off@697` (inicio de `calculator.expression`: `0.17 * 2450` vs `2450 * 0.17`), `tf-p07-off@693` (inicio de `calculator.expression`: `8281 ** 0.5` vs `sqrt(8281)`) y `tf-p19-high@705` (inicio de `query_database.filters` en un esquema sin parámetro `order_by`).
- **Free-run**: `42/42` bloques parseables, `42/42` nombres de función idénticos y `0` filas `no_call`. Las 2 discrepancias son solo en `query_database.filters` (texto libre):
  - **Matiz factual importante de la captura**: en `free-p19-high`, `args_match(engine, oracle)` reporta `filters: 'ORDER BY total_amount DESC' != '' (string)`. Fue el **oráculo bf16** (tras 185 tokens con `<think>`) quien emitió `''`, mientras el **motor** (129 tokens) emitió `'ORDER BY total_amount DESC'`, coincidiendo con el fixture y con ambos lados en esfuerzo `off`.
  - En `free-p20-off`, el motor emitió `status = 'active' AND updated_at >= NOW() - INTERVAL 1 HOUR` y el oráculo `active = true AND updated_at >= NOW() - INTERVAL 1 HOUR` (esquema de tabla sin columnas declaradas; en `high` ambos coincidieron en `status = 'active'`).
- **Contexto de calidad**: PPL `+0.104%` (WikiText-2, barra `+2%`) y `+0.094%` (código, barra `+1%`), con 10x–20x de margen. Rechazar el artefacto 6-bit (disparando kernels 8-bit nuevos y +7 GiB de RAM) por empates en el primer token de expresiones equivalentes o por una bifurcación dentro de `<think>` sería un falso negativo.

Sin embargo, **no debe enmendarse a ciegas antes de verificar que los 3 volteos TF (y las primeras divergencias de los 2 free-run) son efectivamente empates no-decisivos** y no un error de margen alto en algún operador o posición.

---

### (2) ¿Merece la pena la sonda antes de decidir?

**Sí, rotundamente.** El coste es mínimo (~1% del barrido `oracle-score`, en GPU capa a capa, sin re-ejecutar `oracle-generate` en CPU) y evita el error grave de enmendar una barra congelada sin saber si oculta un defecto real.

Dos requisitos técnicos clave para que la sonda sirva y no deje agujeros:
1. **Ampliar la sonda de 3 a 5 secuencias**: además de las 3 secuencias TF afectadas (`tf-p19-high`, `tf-p06-off`, `tf-p07-off`), re-puntuar en el mismo barrido las 2 trayectorias free-run del motor que difieren (`free-p19-high`, `free-p20-off`, con `prompt + gen_ids`). Una sonda solo sobre TF **no resuelve** el fallo `20/21` de free-run.
2. **Registrar más que solo `top-2`**: por cada posición objetivo, guardar `(top1_id, top2_id, z1, z2, max_abs_z, z_engine_token)` del oráculo bf16.
   - Sin `z_engine_token` no puede comprobarse que en un empate no-decisivo el motor eligió un candidato cercano (si `top1` y `top2` empatan pero el motor emite un token absurdo de rango 50,000, eximir la posición sin cota graduada sería fail-open).
   - Sin `max_abs_z` (o una escala independiente del motor) no puede aplicarse el umbral sin caer en la **tautología D2** ya documentada en `slotstream_spark/model/families/qwen4_goldens.py`: usar `max |z_engine - z_oracle|` de la propia fila hace que *ninguna* fila volteada pueda ser decisiva por desigualdad triangular.

**Regla de decisión pre-fijada antes de leer la sonda (cero calibración a posteriori):**
- Si la sonda muestra **alguna** divergencia en posición decisiva o con brecha `z_oracle[top1] - z_oracle[engine_tok] > thr` -> **MANTENER** el FAIL y depurar la causa (bug de glue/estado/kernel o cláusula de reversión de la spec).
- Si la sonda confirma que los 3 volteos TF y las primeras divergencias de `free-p19-high` y `free-p20-off` caen dentro de la banda no-decisiva pre-congelada y los bloques free-run del motor son consistentes con el oráculo -> **ENMENDAR** formalmente con la regla exacta pre-registrada abajo (sin ajustar constantes tras ver la sonda).

---

### (3) Regla candidata exacta (pre-registrada antes de la sonda, solo constantes ya congeladas)

Todas las constantes ya están congeladas en el repo (`FROZEN_SPREAD = 0.0088` de `tests/t0/families/test_qwen4_engine_parity.py` y `test_qwen4_engine_gpu.py`, proveniente de `familias-qwen4-host-window1.md`; `TF_AGREEMENT_MIN = 0.95` de `tools/amd/gate_toolcall_qwen4.py` y `familias-qwen4-spec.md`):

Para cada posición $t$ evaluada por el oráculo bf16, con vector de logits $z_t$ en fp64, $a_t = \arg\max z_t$, segundo máximo $a_t^{(2)}$ y token del motor $b_t$:
- Umbral independiente del motor (evita tautología D2):
  $$\text{thr}_t = 2 \cdot 0.0088 \cdot \max_v |z_t[v]|$$
- Margen y brecha del oráculo:
  $$m_t = z_t[a_t] - z_t[a_t^{(2)}], \qquad g_t = z_t[a_t] - z_t[b_t]$$
- Posición **decisiva**: $m_t > \text{thr}_t$. Posición **no-decisiva**: $m_t \le \text{thr}_t$.

*(Nota honesta sobre `0.0088`: proviene de la dispersión `bf16` vs `fp32` del fixture de 3 capas, por lo que a 40 capas es conservadora —~0.3–0.6 nats en logits típicos—; si las 5 secuencias la superan limpiamente, la prueba es aún más fuerte sin introducir ningún número nuevo.)*

**Condiciones vinculantes de PASS (ambos esfuerzos `high` y `off`):**
1. **Mitad teacher-forced (21 secuencias por esfuerzo):**
   - Acuerdo argmax global sobre los bloques `tc/*` $\ge 0.95$ (sin cambios).
   - **0** divergencias en posiciones de nombre de función (incondicional).
   - **Pin de fuerza** (espejo de `test_qwen4_engine_parity.py`): las posiciones decisivas deben cubrir al menos el `95%` de `name_value_positions` en cada esfuerzo (si no, FAIL/rechazo).
   - En cada posición decisiva de `name_value_positions`: $b_t = a_t$ (**0** divergencias decisivas).
   - En cada posición no-decisiva de `name_value_positions`: $g_t \le \text{thr}_t$ (cota graduada; prohíbe tokens fuera de banda en empates).
2. **Mitad free-run (21 prompts por esfuerzo):**
   - Incondicional en las `21/21` filas: bloque `<tool_call>` parseable (`0` `no_call`), nombre de función idéntico al del oráculo, conjunto exacto de claves de parámetro (`missing == []`, `extra == []`), e igualdad canónica exacta en todo parámetro tipado (`enum`, `integer`, `number`, `math_expression`, `path`).
   - Una fila que cumple todo lo anterior y difiere **únicamente** en un parámetro de tipo `string` pasa **solo si** supera el re-puntuado de la trayectoria completa del motor (`prompt + engine_gen_ids`) con el oráculo bf16 (patrón `familias-dm7-h4-toolgate.md`):
     1. En el **primer token de divergencia** $t^*$ entre `engine_gen_ids` y `oracle_gen_ids` (prefijo común idéntico): $m_{t^*} \le \text{thr}_{t^*}$ y $g_{t^*} \le \text{thr}_{t^*}$.
     2. Dentro del propio bloque `<tool_call>` generado por el motor (re-puntuado por el oráculo bf16): acuerdo argmax $\ge 0.95$, **0** divergencias decisivas en sus posiciones de nombre/valor y $g_t \le \text{thr}_t$ en las no-decisivas.

**Qué se corre exactamente:**
1. **Ahora (sonda diagnóstica, sin tocar la spec):** extender `oracle_bf16_qwen4.py score` (o un subcomando diagnóstico) para emitir `(top1_id, top2_id, z1, z2, max_abs_z)` más `z_engine_token` y correrlo **solo** sobre las 3 secuencias TF divergentes y las 2 secuencias free-run del motor (`free-p19-high`, `free-p20-off`). No se re-corren `engine-quality`, `engine-tf`, `engine-free`, `oracle-generate` ni los gates de calidad o memoria.
2. **Solo si la sonda cumple el criterio pre-fijado (enmienda + cierre oficial):** registrar la enmienda en `db/records/decisions/`, actualizar `oracle_bf16_qwen4.py` y `gate_toolcall_qwen4.py` (con tests unitarios que verifiquen el fallo ante divergencia decisiva, token fuera de banda en empate y caída del pin de fuerza), y re-ejecutar únicamente `oracle-score` sobre las 42 secuencias TF + re-puntuado bf16 de las filas free-run divergentes + `judge-toolcall` + `record` (reutilizando `engine-tf`, `engine-free` y `oracle-generate` intactos, verificados por `sha256`).DENIED TOOL_ERROR {"conversation_id":"375aeec7-8fd2-4385-8de8-a026ed6e0c6a","step_index":32,"state":"ERROR","step_type":"tool","tool_name":"run_command","duration_seconds":0.447922,"tool_info":{"name":"run_command","parameters":{"CommandL

