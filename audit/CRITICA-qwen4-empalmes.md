# Re-crítica de los empalmes entre los dos planes de la build de Qwen4

Fecha: 2026-12-06. Autor: agente crítico (GLM-5.4), solo lectura sobre esta copia. Objeto: `PLAN-qwen4-punto1-loader.md` y `PLAN-qwen4-punto2-packer.md` después de los ajustes que pidieron las dos críticas del 2026-12-05. Alcance: los cuatro puntos encargados. Lo que aquellas críticas ya aprobaron y no cambió no se volvió a auditar.

Método: lectura completa de los dos planes, las dos críticas y la nota de memoria; recuento de las mutaciones del manifiesto; recálculo en Python puro, sin escribir bytecode, de las cifras nuevas sobre la spec real; ejecución de los dos comandos de la claim V17; lectura de las líneas citadas de `slotio` y de la cabecera del CSV de tensores. Sin git y sin tocar ningún archivo salvo este.

P1 es el plan del punto 1 y P2 el del punto 2. Los números entre paréntesis son líneas del plan.

| Ajuste | Estado |
|---|---|
| P1 · M1 resuelto en D2 con la opción A | aplicado (:21) |
| P1 · frase de `info` en `PACKER_FIELDS` | aplicado (:101) |
| P1 · comparación tipada con 20 mutaciones | aplicado (:101, :102, :104); las 20 están contadas. Quedó un 19 en :240 |
| P1 · o3 declinado, con su razón | aplicado (:92) |
| P1 · o4 | aplicado en :92, con un choque nuevo: el punto 1 declara como orden de archivo el de su layout, y P2 :157 escribe los buffers primero y el resto por nombre, con una prueba que lo fija. La lectura no depende del orden, así que no rompe nada |
| P1 · m1 (`allow_buffered=True`, 393,216 B) | aplicado (:173, :174); los dos lanzamientos de o2 también (:173) |
| P1 · m5 (`hidden_size` 2048, 393,216, (256, 512) con k 2048) | aplicado (:112, :147, :174). Una cifra inexacta: la lista de K de :112 todavía trae 256, que ya no ocurre con hidden 2048 (quedan 64, 128, 2048 y 8192) |
| P1 · m3 y m4 (paso 13, AC6, rollback) | aplicado (:190-196, :260, :286-288). Sin actualizar: :12 y :13 siguen diciendo que ningún archivo existente se modifica y que no hay paso de documentación, :20 habla de diff cero y :311 de que ningún paso es ligero |
| P1 · m2 (comando de V17) | aplicado (:224): el comando nuevo imprime 0 y el viejo 5 |
| P1 · m6 (`cwd=ROOT` en las tres pruebas de subproceso) | aplicado mal: va explícito en :70 y :129; en :174 quedó la redacción de antes, que no fija el directorio del subproceso |
| P1 · o6 (cita de `ensure.cpp:107`) | aplicado (:54); las líneas citadas dicen lo que el plan les atribuye |
| P1 · o10 (prueba l de `CHUNK_BYTES`) | aplicado (:70) |
| P2 · C1 a C9 sobre `qwen4_artifact`, con la decisión de propiedad | aplicado (:41-53). Redacción vieja sin actualizar: :9 (seis símbolos, mapeo de nombres aún pendiente) y :302 (consumo solo hasta C6) |
| P2 · manifiesto desde `manifest_template`, extras bajo `info` | aplicado (:59, :165). La prueba de :93 supone que la plantilla sola pasa la validación, y P1 :101 la rechaza sin los campos del packer: tal como está, esa prueba falla |
| P2 · paso 5 como `synth_qwen4_pack.py` que reutiliza los helpers | aplicado (:124-125, :15, FILES 15) |
| P2 · paso 3 como wrappers sin codec propio | aplicado en :108-109. Restos fuera del paso: :149 y :157 siguen usando el nombre suelto del codificador de filas y el del codec viejo de 8 bits, que el paso 3 ya no define; :287 le atribuye pruebas que ya no tiene |
| P2 · m1 (`allow_buffered=True`) | aplicado mal, a medias: :133 cubre las pruebas de los pasos 6 a 8 y :173 el CLI; las de los pasos 9 y 10, que abren el checkpoint dentro de `pack()` y `verify()`, no lo dicen |
| P2 · m2 (cabecera de once columnas) | aplicado (:101, :125); coincide con el CSV |
| P2 · m3 (tabla antes de expertos, prueba sin `experts.bin.tmp`) | aplicado (:148, :157, :149) |
| P2 · m4 (diferencias como entradas de `mismatches`) | aplicado (:165) |
| P2 · m5 (guardia de mismo proceso) | aplicado (:165). Dos huecos nuevos: la firma de `verify` de esa misma línea no lleva el permiso de prueba, y la prueba en proceso del CLI de :173 hace pack y verify en el mismo proceso sin forma de pedirlo |
| P2 · m6 (`$CAP` sin cambiar el código de salida, sin bytecode) | aplicado (:173) |
| P2 · m7 (preflight de espacio) | no aplicado: no hay comprobación de espacio libre en disco ni mapeo de `OSError` o `RuntimeError` al código de salida 2 |
| P2 · m8 (tres pruebas de contenedor declaradas) | aplicado (:13) |
| P2 · o2 (procfs ausente en Linux) | aplicado (:117) |
| P2 · o3 (borrado del reporte viejo) | aplicado (:165) |
| P2 · o6 (`ngram_rows_per_shard` y `ngram_parts` desde la spec) | aplicado (:101) |
| P2 · o9 (`SUMS_SHA256`) | aplicado (:117, :133), con un choque nuevo: el fixture escribe su propio `SHA256SUMS`, cuyo digest no es el fijado, así que la primera prueba del paso 6 sería rechazada |
| P2 · M2 (`check_residents_header` en verify, prueba de orden libre) | aplicado (:165, con `test_header_order_is_free`). Lo que la crítica pidió para la ventana de host, abrir el artefacto real con el loader del punto 1, no quedó escrito |

## Los cuatro empalmes

1. Nombres y firmas del contrato: cerrado. Las nueve entradas de P2 coinciden con el punto 1 en nombre, argumentos y forma de retorno; solo queda la redacción vieja de P2 :9 y :302.
2. Fixture compartido sin colisión: cerrado. El punto 2 crea su propio archivo e importa del del punto 1 los tres helpers.
3. Manifiesto que `check_manifest` acepta: cerrado. Sale de la plantilla, más los cinco campos del packer, más un `info`; el fallo está en la prueba de P2 :93, no en el manifiesto.
4. Quién codifica y quién verifica: cerrado. La decisión está escrita en P1 :21 y P2 :41, y los pasos 3 y 9 de P2 la ejecutan. En P2 :157 quedan tres restos del texto nuevo, que fallan ruidoso en la primera prueba de pack: el nombre del codec viejo de 8 bits; el `encode_rows` que se pasa al verificador de bordes es el wrapper de tres argumentos, cuando ese verificador lo llama con las filas crudas del checkpoint; y el verificador del embedding recibe la ruta final antes del renombrado.

## Cifras de los textos nuevos

Recalculadas y exactas: 393,216 B; (256, 512) con k 2048; 20 mutaciones; las 110 claves del fixture, que no dependen de hidden; las formas y las 1,724 claves del paso 1 de P2; 15,335,424 B, 3,744 B, 18 proyecciones, 24 anclas, 17 claves, 654,311,424 B y 1,017,118,720 B. La única inexacta es la lista de K de P1 :112.

## Hallazgos nuevos

BLOQUEANTE o MAYOR: ninguno. Los restos de la tabla son MENOR y cada uno lo caza una prueba del propio plan. Aun así, una ejecución literal del punto 2 se detiene en sus pasos 1, 6, 9 y 11 hasta limpiarlos, así que conviene hacerlo en una pasada antes de lanzar.

VEREDICTO_EMPALMES_QWEN4: CERRADO
