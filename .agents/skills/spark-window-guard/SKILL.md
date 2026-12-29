---
name: spark-window-guard
description: Audita cambios de runtime y operación de slotstream-spark respetando la ventana 04:00-23:59, deploy/guard.sh, solo texto (400 en imagen) y puertos 127.0.0.1:18434/18435.
---

# Guardia operativa de `slotstream-spark`

## Pasos
1. Revisa si la operación afecta la ventana operativa `04:00-23:59` o los puertos locales `127.0.0.1:18434` / `18435`.
2. Para cualquier control de ciclo de vida del servicio, usa `deploy/guard.sh` (nunca `systemctl restart` ni `pkill` directos sobre `slotstream`).
3. Confirma que las entradas con imagen continúen rechazándose con HTTP `400` (servicio solo texto).
4. Verifica que `model.lock.json` y `SHA256SUMS.model` permanezcan íntegros si se tocaron rutas de carga de modelo.

## Checklist de verificación
- [ ] Ventana `04:00-23:59` respetada.
- [ ] Control del servicio enrutado por `deploy/guard.sh`.
- [ ] Respuesta HTTP `400` verificada para payloads de imagen.
- [ ] Puertos `127.0.0.1:18434` y `18435` sin colisiones.
