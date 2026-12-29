# Ventana operativa y guarda de `slotstream-spark`

- Respeta la ventana de servicio `04:00-23:59` y los servicios gestionados mediante `deploy/guard.sh`.
- Prohibido reiniciar, detener o matar directamente el motor `slotstream` por fuera de `deploy/guard.sh`.
- El endpoint es únicamente de texto en `127.0.0.1:18434` y `127.0.0.1:18435`; toda petición con imagen debe seguir devolviendo HTTP `400`.
- Activa cambios solo para parches de runtime o auditorías explícitas; no alteres `model.lock.json` ni `SHA256SUMS.model` sin verificación explícita de integridad.
