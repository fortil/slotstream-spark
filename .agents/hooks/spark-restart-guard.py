#!/usr/bin/env python3
"""Bloquea reinicios o kill directos del motor slotstream-spark fuera de deploy/guard.sh."""
import json
import re
import sys

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.exit(0)

def main():
    try:
        payload = json.load(sys.stdin)
    except Exception:
        emit({})
    args = (payload.get("toolCall") or {}).get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    if not cmd:
        emit({})

    if "guard.sh" in cmd:
        emit({})

    if re.search(
        r"systemctl\b[^\n]*(restart|stop|reload)[^\n]*slotstream|pkill\b[^\n]*slotstream|killall\b[^\n]*slotstream",
        cmd,
        re.IGNORECASE,
    ):
        emit({
            "decision": "deny",
            "reason": "No reinicies ni termines slotstream directamente. Usa deploy/guard.sh para respetar la ventana 04:00-23:59 y el estado del servicio.",
        })

    emit({})

if __name__ == "__main__":
    main()
