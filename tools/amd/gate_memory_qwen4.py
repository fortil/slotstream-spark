#!/usr/bin/env python3
"""The memory and coexistence gate of Qwen4 on the host.

It judges the engine processes the quality and tool-calling gates already ran next to the
resident neighbor: the preflight thresholds at the byte, the peak by phase and by simultaneous
host readings, the floor, the neighbor's GTT and the leak bound over the quality run. It never
sums two lifetime maxima: the load phase peaks in host memory and the serve phase on the
device, so the two never coexist.

Subcommands: `plan`, `threshold` (the nine accept and refuse cases on real guard objects over
fake meminfo and drm files), `judge` and `record`. Every criterion is a module constant with
its source. Nothing here reads a clock.

Exit codes: 0 ok or PASS, 1 FAIL, 2 an input refusal or a window that is not a baseline or
stationary one.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_gate_common as gc  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402

LABEL = "familias-qwen4-gate-memory"
LEAK_BOUND_MIB = 2048                  # spec row "Memory and soak" (the Step soak harness default)
FLOOR = pack_qwen4.DM12_FLOOR_BYTES    # 12 GiB, pack_qwen4.py DM12_FLOOR_BYTES
NEIGHBOR_LIMIT_MIB = gc.NEIGHBOR_LIMIT_MIB   # 39,612 (tools/amd/ENGINE-SMOKE-WINDOW.md)
RC_OK, RC_FAIL, RC_REFUSED = gc.RC_OK, gc.RC_FAIL, gc.RC_REFUSED
Refused = gc.Refused
MIB = 1 << 20


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{Path(path).name} is unreadable: {e}") from e


def _write_json(path, obj) -> None:
    pack_qwen4.atomic_write_json(path, obj)


# --- plan ----------------------------------------------------------------------------------------
def cmd_plan(args, spec) -> int:
    need = gc.need_for(spec)
    guard = gc.gate_guard("/dev/null", need, spec, "/dev/null")
    shipped = rt.engine_guard("/dev/null", need)
    print(json.dumps({
        "label": LABEL, "engine_config": gc.engine_config(spec), "budget": need,
        "declared_peak_bytes": need["peak_bytes"], "load_phase": need["load_phase"],
        "serve_phase": need["serve_phase"], "floor_bytes": FLOOR,
        "guard_min_mem_available": FLOOR + need["peak_bytes"],
        "neighbor_preflight_limit_mib": NEIGHBOR_LIMIT_MIB,
        "gate_own_device_mib": gc.gate_own_device_mib(spec, need),
        "gtt_limit_mib": guard.gtt_limit_mib, "leak_bound_mib": LEAK_BOUND_MIB,
        "shipped_engine_guard_gtt_limit_mib_not_used": shipped.gtt_limit_mib}, sort_keys=True))
    return RC_OK


# --- threshold -----------------------------------------------------------------------------------
def _outcome(fn) -> str:
    try:
        fn()
    except pack_qwen4.PackError as e:
        return f"{'refuse' if e.exit_code == 75 else 'cut'}({e.exit_code})"
    return "pass"


def build_threshold(spec) -> dict:
    """The nine cases of the plan, on real guard objects over meminfo and drm files that live in
    a temporary directory."""
    need = gc.need_for(spec)
    kb_accept = -(-(FLOOR + need["peak_bytes"]) // 1024)
    kb_floor = FLOOR // 1024
    kb_big = kb_accept + (64 << 20)
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counter = [0]

        def guard(kb, gtt_mib):
            counter[0] += 1
            meminfo = root / f"meminfo{counter[0]}"
            meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {kb} kB\n")
            dev = root / f"drm{counter[0]}" / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_gtt_used").write_text(str(gtt_mib << 20))
            return gc.gate_guard(str(meminfo), need, spec, str(dev.parent.parent))

        limit = guard(kb_big, 0).gtt_limit_mib

        def add(name, value, unit, expected, fn):
            observed = _outcome(fn)
            cases.append({"name": name, "value": value, "unit": unit, "expected": expected,
                          "observed": observed, "ok": observed == expected})

        base = 1000
        add("preflight_mem_accept", kb_accept, "kB", "pass", guard(kb_accept, base).preflight)
        add("preflight_mem_refuse", kb_accept - 1, "kB", "refuse(75)", guard(kb_accept - 1, base).preflight)
        add("neighbor_accept", NEIGHBOR_LIMIT_MIB, "MiB", "pass",
            lambda: gc.neighbor_preflight(_drm(root, NEIGHBOR_LIMIT_MIB, "n1")))
        add("neighbor_refuse", NEIGHBOR_LIMIT_MIB + 1, "MiB", "refuse(75)",
            lambda: gc.neighbor_preflight(_drm(root, NEIGHBOR_LIMIT_MIB + 1, "n2")))
        add("guard_preflight_over_neighbor_limit", NEIGHBOR_LIMIT_MIB + 1, "MiB", "pass",
            guard(kb_big, NEIGHBOR_LIMIT_MIB + 1).preflight)
        add("checkpoint_gtt_pass", limit, "MiB", "pass", lambda: guard(kb_big, limit).checkpoint("gtt"))
        add("checkpoint_gtt_cut", limit + 1, "MiB", "cut(76)", lambda: guard(kb_big, limit + 1).checkpoint("gtt"))
        add("checkpoint_floor_pass", kb_floor, "kB", "pass", lambda: guard(kb_floor, base).checkpoint("floor"))
        add("checkpoint_floor_cut", kb_floor - 1, "kB", "cut(76)",
            lambda: guard(kb_floor - 1, base).checkpoint("floor"))
    return {"label": LABEL, "floor_bytes": FLOOR, "declared_peak_bytes": need["peak_bytes"],
            "guard_min_mem_available": FLOOR + need["peak_bytes"], "gtt_limit_mib": limit,
            "neighbor_limit_mib": NEIGHBOR_LIMIT_MIB, "cases": cases,
            "all_ok": all(c["ok"] for c in cases)}


def _drm(root, mib, name) -> str:
    dev = Path(root) / name / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(mib << 20))
    return str(Path(root) / name)


def cmd_threshold(args, spec) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = build_threshold(spec)
    _write_json(out / "threshold.json", doc)
    bad = [c["name"] for c in doc["cases"] if not c["ok"]]
    print(f"memory: threshold {'ok' if not bad else 'FAILED ' + ', '.join(bad)}")
    return RC_OK if doc["all_ok"] else RC_FAIL


# --- judge ---------------------------------------------------------------------------------------
def _load_engine(path, declared, limit_mib):
    doc = _read_json(path)
    name = Path(path).stem
    if doc.get("status") != "ok":
        raise Refused(f"{name} is not status ok: not a stationary window")
    rows = doc.get("rows") or []
    mem = doc.get("memory")
    if not mem or not rows or any("host" not in r or not r["host"] for r in rows):
        raise Refused(f"{name} lacks the memory block or a host sample")
    if mem.get("declared") != declared:
        raise Refused(f"{name}: the declared budget differs from the recomputed one")
    if mem.get("gtt_limit_mib") != limit_mib:
        raise Refused(f"{name}: the running GTT limit differs from the recomputed one")
    pre = mem["guard"].get("preflight_gtt_mib")
    if pre is None or pre > NEIGHBOR_LIMIT_MIB:
        raise Refused(f"{name}: the neighbor GTT at preflight is {pre}, over {NEIGHBOR_LIMIT_MIB} MiB: "
                      f"not a baseline window")
    return name, doc


def _process_row(name, doc) -> dict:
    mem, rows = doc["memory"], doc["rows"]
    guard = mem["guard"]
    samples = [r["host"] for r in rows]
    min_free = min([s["free_bytes"] for s in samples] + [guard["min_free_bytes"]])
    max_gtt = max([s["gtt_mib"] for s in samples] + [guard["max_gtt_mib"]])
    return {"process": name, "declared_peak_bytes": mem["declared"]["peak_bytes"],
            "preflight_free_bytes": guard["preflight_free_bytes"], "min_free_bytes": min_free,
            "host_drop_bytes": guard["preflight_free_bytes"] - min_free,
            "max_gtt_mib": max_gtt, "gtt_limit_mib": mem["gtt_limit_mib"],
            "preflight_gtt_mib": guard["preflight_gtt_mib"], "guard_all_ok": bool(guard["all_ok"]),
            "load": mem["load"], "serve": mem["serve"], "status": mem.get("status"),
            "declared_load_phase": mem["declared"]["load_phase"],
            "declared_serve_phase": mem["declared"]["serve_phase"], "samples": len(samples)}


def _leak(doc) -> dict:
    samples = [r["host"] for r in doc["rows"]]
    if len(samples) < 2:
        raise Refused("the leak run holds fewer than two host samples")
    a, b = samples[0], samples[-1]
    rss = b["vm_rss_bytes"] - a["vm_rss_bytes"]
    dev = b["device_reserved_bytes"] - a["device_reserved_bytes"]
    own = max(rss, dev)
    mem_drop = a["free_bytes"] - b["free_bytes"]
    gtt_growth = b["gtt_mib"] - a["gtt_mib"]
    return {"samples": len(samples), "rss_growth_mib": rss / MIB, "device_growth_mib": dev / MIB,
            "own_growth_mib": own / MIB, "host_mem_drop_mib": mem_drop / MIB,
            "host_gtt_growth_mib": gtt_growth,
            "external_mem_drift_mib": (mem_drop - own) / MIB,
            "external_gtt_drift_mib": gtt_growth - dev / MIB}


def cmd_judge(args, spec) -> int:
    threshold = _read_json(args.threshold)
    need = gc.need_for(spec)
    declared = {("allowance" if k == "runtime" else k): v for k, v in need.items()}
    limit = gc.gate_guard("/dev/null", need, spec, "/dev/null").gtt_limit_mib
    engines = [_load_engine(p, declared, limit) for p in args.engine]
    leak_name, leak_doc = _load_engine(args.leak_from, declared, limit)
    procs = [_process_row(n, d) for n, d in engines]
    leak = _leak(leak_doc)
    bound = LEAK_BOUND_MIB
    own_fail, other_fail = [], []
    if leak["rss_growth_mib"] > bound:
        own_fail.append(f"own_growth_rss: {leak['rss_growth_mib']:.0f} MiB is over {bound}")
    if leak["device_growth_mib"] > bound:
        own_fail.append(f"own_growth_device: {leak['device_growth_mib']:.0f} MiB is over {bound}")
    external = (leak["external_mem_drift_mib"] > bound) or (leak["external_gtt_drift_mib"] > bound)
    if not threshold.get("all_ok"):
        other_fail.append("threshold: a preflight or checkpoint case is not ok")
    for p in procs:
        n = p["process"]
        if not p["guard_all_ok"]:
            other_fail.append(f"guard_events:{n}: a guard event is not ok")
        if p["min_free_bytes"] < FLOOR:
            other_fail.append(f"floor:{n}: {p['min_free_bytes']} B is under the floor")
        if p["max_gtt_mib"] > p["gtt_limit_mib"]:
            other_fail.append(f"gtt_limit:{n}: {p['max_gtt_mib']} MiB is over {p['gtt_limit_mib']}")
        if p["host_drop_bytes"] > p["declared_peak_bytes"]:
            other_fail.append(f"peak:{n}: the host drop {p['host_drop_bytes']} B is over the declared peak")
        if p["load"]["host_hwm_bytes"] > p["declared_load_phase"]:
            other_fail.append(f"load_host:{n}: the load-phase host mark is over the declared load phase")
        if p["load"]["device_max_reserved_bytes"] > p["declared_load_phase"]:
            other_fail.append(f"load_device:{n}: the load-phase device peak is over the declared load phase")
        if p["serve"]["device_max_reserved_bytes"] > p["declared_serve_phase"]:
            other_fail.append(f"serve_device:{n}: the serve-phase device peak is over the declared serve phase")
    if leak["host_mem_drop_mib"] > bound:
        other_fail.append(f"host_drift_mem: {leak['host_mem_drop_mib']:.0f} MiB is over {bound}")
    if leak["host_gtt_growth_mib"] > bound:
        other_fail.append(f"host_drift_gtt: {leak['host_gtt_growth_mib']:.0f} MiB is over {bound}")
    if not own_fail and external:
        raise Refused(f"the neighbor moved more than {bound} MiB during the leak run (memory "
                      f"{leak['external_mem_drift_mib']:.0f}, GTT {leak['external_gtt_drift_mib']:.0f}): "
                      f"not a stationary window")
    failures = own_fail + other_fail
    verdict = "PASS" if not failures else "FAIL"
    first = failures[0] if failures else None
    summary = {"label": LABEL, "verdict": verdict, "first_failure": first, "failures": failures,
               "bars": {"leak_bound_mib": bound, "floor_bytes": FLOOR,
                        "neighbor_limit_mib": NEIGHBOR_LIMIT_MIB},
               "threshold": {"all_ok": bool(threshold.get("all_ok")), "cases": threshold.get("cases")},
               "processes": procs, "leak_from": leak_name, "leak": leak,
               "env": _env_beside(args.leak_from)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "memory-summary.json", summary)
    rc = RC_OK if verdict == "PASS" else RC_FAIL
    _write_json(out / "verdict.json", {"rc": rc, "verdict": verdict, "first_failure": first})
    print(f"memory: {verdict}" + (f" ({first})" if first else ""))
    return rc


def _env_beside(path):
    env = Path(path).parent / "env.json"
    try:
        return json.loads(env.read_text())
    except (OSError, ValueError):
        return None


# --- record --------------------------------------------------------------------------------------
def _gib(n) -> str:
    return f"{n / (1 << 30):.2f} GiB"


def cmd_record(args) -> int:
    capture = Path(args.capture)
    summary = _read_json(capture / "memory-summary.json")
    verdict = _read_json(capture / "verdict.json")
    cap_id = Path(args.cap_rel.rstrip("/")).name
    leak = summary["leak"]
    if args.log_line:
        print(f"- {args.date} Qwen4 memory and coexistence gate: record {LABEL}, verdict "
              f"{summary['verdict']}, capture {cap_id}; {len(summary['processes'])} engine processes "
              f"judged by phase and by simultaneous host readings next to the resident neighbor, own "
              f"growth {leak['own_growth_mib']:.0f} MiB against the {summary['bars']['leak_bound_mib']} "
              f"MiB bound over {leak['samples']} samples; no timing was taken.")
        return RC_OK
    env = summary.get("env")
    lines = [f"# {LABEL}: declared budget, preflight thresholds, peak and leak of the engine next to the resident neighbor",
             f"Date: {args.date}",
             f"Capture: {args.cap_rel.rstrip('/')}/",
             "Command: the memory steps of tools/amd/gates_chain_qwen4.sh, as written in "
             "tools/amd/GATES-WINDOW.md"]
    if env:
        lines.append(gc.backend_line(env) + (f", image {args.image_digest}" if args.image_digest else ""))
    lines += ["", "| case | value | unit | expected | observed | ok |", "|---|---|---|---|---|---|"]
    for c in summary["threshold"]["cases"] or []:
        lines.append(f"| {c['name']} | {c['value']} | {c['unit']} | {c['expected']} | {c['observed']} | {c['ok']} |")
    lines += ["", "| process | declared peak | host drop | load host mark | load device peak | "
                  "serve device peak | floor min free | GTT max (MiB) | GTT limit (MiB) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for p in summary["processes"]:
        lines.append(f"| {p['process']} | {_gib(p['declared_peak_bytes'])} | {_gib(p['host_drop_bytes'])} | "
                     f"{_gib(p['load']['host_hwm_bytes'])} | {_gib(p['load']['device_max_reserved_bytes'])} | "
                     f"{_gib(p['serve']['device_max_reserved_bytes'])} | {_gib(p['min_free_bytes'])} | "
                     f"{p['max_gtt_mib']} | {p['gtt_limit_mib']} |")
    lines += ["", f"Leak over {leak['samples']} samples of {summary['leak_from']}: own growth "
                  f"{leak['own_growth_mib']:.0f} MiB (RSS {leak['rss_growth_mib']:.0f}, device "
                  f"{leak['device_growth_mib']:.0f}), host MemAvailable drop {leak['host_mem_drop_mib']:.0f} MiB, "
                  f"host GTT growth {leak['host_gtt_growth_mib']:.0f} MiB, neighbor drift "
                  f"{leak['external_mem_drift_mib']:.0f} MiB of memory and {leak['external_gtt_drift_mib']:.0f} MiB "
                  f"of GTT, bound {summary['bars']['leak_bound_mib']} MiB.",
              "INFO the 8 h soak stays a production requirement: this window covers the single quality "
              "engine process only."]
    if verdict["verdict"] == "PASS":
        reason = ("the preflight accepts and refuses at the byte, every process stays inside its declared "
                  "phases, the floor and the running GTT limit, the neighbor stayed at baseline and the "
                  "leak bound holds; nothing was timed")
    else:
        reason = f"first failure {summary['first_failure']}; nothing was timed"
    lines += ["", f"Verdict: {verdict['verdict']} — {reason}"]
    print("\n".join(lines))
    return RC_OK


# --- main ----------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    thr = sub.add_parser("threshold")
    thr.add_argument("--out", required=True)
    jud = sub.add_parser("judge")
    jud.add_argument("--threshold", required=True)
    jud.add_argument("--engine", action="append", required=True)
    jud.add_argument("--leak-from", required=True)
    jud.add_argument("--out", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--capture", required=True)
    rec.add_argument("--cap-rel", required=True)
    rec.add_argument("--date", required=True)
    rec.add_argument("--image-digest", default=None)
    rec.add_argument("--log-line", action="store_true")
    return parser


def main(argv=None, *, spec=QWEN4) -> int:
    try:
        args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else RC_REFUSED
    try:
        if args.command == "plan":
            return cmd_plan(args, spec)
        if args.command == "threshold":
            return cmd_threshold(args, spec)
        if args.command == "judge":
            return cmd_judge(args, spec)
        return cmd_record(args)
    except Refused as e:
        print(f"memory: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())
