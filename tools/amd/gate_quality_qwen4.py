#!/usr/bin/env python3
"""The quality gate of Qwen4 on the host: perplexity of the packed engine against the bf16 oracle.

Five subcommands: `plan` (constants and budgets, no torch), `corpus` (the WikiText-2 and code
sequences with their hashes), `engine` (the engine scores every sequence in sub-blocks), `judge`
(the pre-registered bars against the oracle's scores) and `record` (the measurement record and
its log line). Every criterion below is a module constant with its source, and nothing takes a
threshold from the command line. Nothing here reads a clock.

Exit codes: 0 ok or PASS, 1 FAIL or an unexpected error, 2 an input or environment refusal,
75 the memory guard refused, 76 the memory guard cut.

Top-level imports are the standard library, numpy and the pure repository modules: torch loads
only inside the torch path.
"""
import argparse
import hashlib
import os
import json
import math
import random
import sys
import tomllib
from itertools import zip_longest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
from slotstream_spark.engine import score  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_artifact  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer  # noqa: E402

import ppl_wikitext  # noqa: E402  (tools/quality, put on the path by qwen4_oracle_ckpt)

LABEL = "familias-qwen4-gate-quality"
_PPL = tomllib.loads((ROOT / "slotstream_spark/config/numeric_contract.toml").read_text())["perplexity"]
# The rows of the WikiText-2 test split pinned by tools/quality/fetch_wikitext.sh; the same sha256
# as the Step records familias-step-h2 and f9-quality.
WIKITEXT_ROWS_SHA256 = "5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c"
WIKITEXT_WINDOWS = _PPL["windows"]            # 145, numeric_contract.toml [perplexity] windows
WINDOW_TOKENS = _PPL["window_tokens"]         # 2048
PPL_REL_TOL = _PPL["oracle_rel_tol"]          # 0.02, spec row "PPL, WikiText-2": within +2%
WINDOW_REL_TOL = 0.02                         # spec row "PPL, WikiText-2": every window inside 2%
CODE_WINDOWS = _PPL["oracle_windows"]         # 32, the S0.7 code corpus size
CODE_SEED = 5                                 # the S0.7 seed (tools/trace_family.py code_rows)
CODE_LIMIT_TOKENS = 131072                    # the S0.7 limit_tokens
CODE_REL_TOL = 0.01                           # spec row "PPL, Python and JSON": within +1%
TARGET_REL = 0.01                             # spec target +1% for WikiText-2, INFO only
CODE_FILE_CHARS_MAX = 16384                   # characters kept of one file
CODE_MIN_KIND_SHARE = 0.25                    # each kind must supply this share of the used tokens
CODE_KINDS = ("py", "json")
SEPARATOR = "\n\n"
RC_OK, RC_FAIL, RC_REFUSED, RC_GUARD, RC_CUT = gc.RC_OK, gc.RC_FAIL, gc.RC_REFUSED, gc.RC_GUARD, gc.RC_CUT
Refused = gc.Refused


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
    print(json.dumps({
        "label": LABEL,
        "constants": {"wikitext_windows": WIKITEXT_WINDOWS, "window_tokens": WINDOW_TOKENS,
                      "ppl_rel_tol": PPL_REL_TOL, "window_rel_tol": WINDOW_REL_TOL,
                      "code_windows": CODE_WINDOWS, "code_rel_tol": CODE_REL_TOL,
                      "code_seed": CODE_SEED, "code_limit_tokens": CODE_LIMIT_TOKENS,
                      "code_file_chars_max": CODE_FILE_CHARS_MAX,
                      "code_min_kind_share": CODE_MIN_KIND_SHARE, "target_rel": TARGET_REL,
                      "wikitext_rows_sha256": WIKITEXT_ROWS_SHA256},
        "engine_config": gc.engine_config(spec), "block_m": gc.DECIDED_BLOCK_M,
        "sub_block": gc.GATE_SUB_BLOCK, "budget": need,
        "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + need["peak_bytes"],
        "gate_own_device_mib": gc.gate_own_device_mib(spec, need),
        "gtt_limit_mib": guard.gtt_limit_mib, "neighbor_limit_mib": gc.NEIGHBOR_LIMIT_MIB},
        sort_keys=True))
    return RC_OK


# --- corpus --------------------------------------------------------------------------------------
def collect_code_rows(roots, limit_tokens, seed) -> list:
    """The code corpus rows `[(kind, text)]`: the sorted `.py` and `.json` files under `roots`,
    each list shuffled with `random.Random(seed)`, each file cut to `CODE_FILE_CHARS_MAX`
    characters, a character quota of `limit_tokens * 3 // 2` per kind, then the two kinds
    interleaved one file at a time. `trace_family.code_rows` is not used: it walks `py + js`
    and stops at its character limit before reading any JSON."""
    rng = random.Random(seed)
    quota = limit_tokens * 3 // 2
    per_kind = {}
    for kind in CODE_KINDS:
        files = sorted(str(p) for root in roots for p in Path(root).rglob(f"*.{kind}") if p.is_file())
        rng.shuffle(files)
        rows, chars = [], 0
        for path in files:
            try:
                text = Path(path).read_text(encoding="utf-8")[:CODE_FILE_CHARS_MAX]
            except (OSError, UnicodeDecodeError):
                continue
            if not text.strip():
                continue
            rows.append(text)
            chars += len(text)
            if chars >= quota:
                break
        per_kind[kind] = rows
    out = []
    for a, b in zip_longest(per_kind["py"], per_kind["json"]):
        if a is not None:
            out.append(("py", a))
        if b is not None:
            out.append(("json", b))
    return out


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


def cmd_corpus(args, spec, rows_pin, counts, code_source) -> int:
    n_wiki, n_code = counts if counts else (WIKITEXT_WINDOWS, CODE_WINDOWS)
    try:
        text, rows_sha = ppl_wikitext.load_text(args.wikitext_dir)
    except SystemExit as e:
        raise Refused(str(e)) from e
    if rows_sha != rows_pin:
        raise Refused(f"the WikiText rows sha256 {rows_sha} is not the pinned {rows_pin}")
    tok = Qwen4Tokenizer.vendored()
    wiki_ids = tok.encode_ordinary(text)
    slices = score.window_slices(len(wiki_ids), WINDOW_TOKENS, n_wiki)
    if len(slices) < n_wiki:
        raise Refused(f"the WikiText stream holds {len(slices)} windows, {n_wiki} are needed")
    rows = code_source(args.code_root) if code_source else collect_code_rows(
        args.code_root, CODE_LIMIT_TOKENS, CODE_SEED)
    sep = tok.encode_ordinary(SEPARATOR)
    code_ids, kinds = [], []
    for kind, row_text in rows:
        row = tok.encode_ordinary(row_text) + sep
        code_ids += row
        kinds += [kind] * len(row)
    used = n_code * WINDOW_TOKENS
    if len(code_ids) < used:
        raise Refused(f"the code stream holds {len(code_ids)} tokens, {used} are needed")
    used_kinds = kinds[:used]
    by_kind = {k: {"files": sum(1 for kk, _ in rows if kk == k),
                   "chars": sum(len(t) for kk, t in rows if kk == k),
                   "tokens_scored": used_kinds.count(k)} for k in CODE_KINDS}
    for k in CODE_KINDS:
        if by_kind[k]["files"] == 0:
            raise Refused(f"the code roots hold no {k} file")
        if by_kind[k]["tokens_scored"] < CODE_MIN_KIND_SHARE * used:
            raise Refused(f"{k} supplies {by_kind[k]['tokens_scored']} of the {used} used code tokens, "
                          f"under the {CODE_MIN_KIND_SHARE} share")
    seqs = {f"wikitext-{i:03d}": wiki_ids[a:b] for i, (a, b) in enumerate(slices)}
    seqs.update({f"code-{i:02d}": code_ids[i * WINDOW_TOKENS:(i + 1) * WINDOW_TOKENS]
                 for i in range(n_code)})
    code_pairs = [[k, t] for k, t in rows]
    meta = {"label": LABEL, "window_tokens": WINDOW_TOKENS, "wikitext_windows": n_wiki,
            "code_windows": n_code}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = ock.write_sequences(out, "quality", seqs, meta)
    _write_json(out.parent / "corpus-meta.json", {
        "label": LABEL, "sequences_sha256": sha,
        "wikitext": {"rows_sha256": rows_sha, "ids_sha256": ppl_wikitext.ids_sha256(wiki_ids),
                     "tokens_total": len(wiki_ids), "windows_available": len(wiki_ids) // WINDOW_TOKENS,
                     "windows_scored": n_wiki},
        "code": {"rows_sha256": _sha_json(code_pairs), "ids_sha256": ppl_wikitext.ids_sha256(code_ids),
                 "tokens_total": len(code_ids), "windows_available": len(code_ids) // WINDOW_TOKENS,
                 "windows_scored": n_code, "seed": CODE_SEED, "kinds": by_kind,
                 "roots": [os.path.basename(r) for r in args.code_root]}})
    print(json.dumps({"status": "ok", "sequences": len(seqs), "sha256": sha}))
    return RC_OK


# --- engine --------------------------------------------------------------------------------------
def _release(kind):
    if kind == "torch":
        import torch
        torch.cuda.empty_cache()


def cmd_engine(args, spec, chunk_bytes, environ) -> int:
    payload = _read_payload(args.sequences, spec)
    out = Path(args.out)
    try:
        engine, raw, counting, guard, need, env = gc.open_engine(args, spec, chunk_bytes, environ)
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, getattr(e, "guard_events", []))
    if (out / "engine-quality.json").exists():
        raw.close()
        raise Refused("engine-quality.json exists: a result is never overwritten")
    kind = args.backend
    rows = []
    try:
        load = gc.mark_load_done(args.status_path, kind)
        for sid, ids in payload["sequences"].items():
            nll, _ = gc.score_sequence(engine, ids, sub=min(gc.GATE_SUB_BLOCK, engine.prefill_chunk),
                                       release=lambda: _release(kind))
            rows.append({"id": sid, "nll_sum": float(nll.sum()), "tokens": len(ids) - 1,
                         "host": gc.host_sample(guard, args.status_path, kind)})
        _write_json(out / "engine-quality.json", {
            "label": LABEL, "status": "ok", "sequences_sha256": payload["sha256"],
            "config": gc.engine_config(spec), "block_m": gc.DECIDED_BLOCK_M, "rows": rows,
            "memory": gc.memory_block(args, need, guard, kind, load),
            "ledger": gc.ledger_summary(engine, counting)})
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, guard.events)
    except Exception as e:
        _write_json(out / "engine-quality.json", {
            "label": LABEL, "status": "error", "error_class": type(e).__name__,
            "sequences_sha256": payload["sha256"], "guard_events": guard.events})
        print(f"quality: the engine stopped on {type(e).__name__}", file=sys.stderr)
        return RC_FAIL
    finally:
        raw.close()


def _read_payload(path, spec):
    try:
        return ock.read_sequences(path, spec)
    except ValueError as e:
        raise Refused(str(e)) from e


# --- judge ---------------------------------------------------------------------------------------
def _corpus_stats(ids, rows_e, rows_o):
    """Aggregate figures of the sequences `ids` (engine rows, oracle rows by id)."""
    nll_e = sum(rows_e[i]["nll_sum"] for i in ids)
    nll_o = sum(float(np.asarray(rows_o[i][0], dtype=np.float64).sum()) for i in ids)
    tokens = sum(rows_e[i]["tokens"] for i in ids)
    windows = []
    for i in ids:
        n = rows_e[i]["tokens"]
        o = float(np.asarray(rows_o[i][0], dtype=np.float64).sum())
        windows.append({"id": i, "ratio": math.exp((rows_e[i]["nll_sum"] - o) / n)})
    return {"windows": len(ids), "tokens": tokens, "ppl_engine": math.exp(nll_e / tokens),
            "ppl_oracle": math.exp(nll_o / tokens), "ratio": math.exp((nll_e - nll_o) / tokens),
            "worst_window": max(windows, key=lambda w: abs(w["ratio"] - 1.0)),
            "window_ratios": [w["ratio"] for w in windows]}


def cmd_judge(args, spec, counts) -> int:
    n_wiki, n_code = counts if counts else (WIKITEXT_WINDOWS, CODE_WINDOWS)
    payload = _read_payload(args.sequences, spec)
    eng = _read_json(args.engine)
    if eng.get("status") != "ok":
        raise Refused("the engine file is not status ok")
    if eng.get("sequences_sha256") != payload["sha256"]:
        raise Refused("the engine file was made over other sequences")
    try:
        oracle = ock.read_score(args.oracle, payload)
    except ValueError as e:
        raise Refused(str(e)) from e
    ids = list(payload["sequences"])
    rows_o = dict(zip(ids, oracle))
    rows_e = {r["id"]: r for r in eng["rows"]}
    if set(rows_e) != set(ids) or any(rows_e[i]["tokens"] != len(payload["sequences"][i]) - 1 for i in ids):
        raise Refused("the engine rows do not match the sequences")
    wiki = [i for i in ids if i.startswith("wikitext-")]
    code = [i for i in ids if i.startswith("code-")]
    failures = []
    values = [r["nll_sum"] for r in eng["rows"]] + [float(np.sum(r[0])) for r in oracle]
    if not all(math.isfinite(v) for v in values):
        failures.append("finite: a non-finite NLL sum")
        stats = None
    else:
        stats = {"wikitext": _corpus_stats(wiki, rows_e, rows_o), "code": _corpus_stats(code, rows_e, rows_o)} \
            if wiki and code else None
    if stats is None and not failures:
        failures.append("counts: a corpus is empty")
    if stats is not None:
        if len(wiki) != n_wiki or len(code) != n_code:
            failures.append(f"counts: {len(wiki)} wikitext and {len(code)} code windows, "
                            f"expected {n_wiki} and {n_code}")
        w, c = stats["wikitext"], stats["code"]
        if abs(w["ratio"] - 1.0) > PPL_REL_TOL:
            failures.append(f"wikitext_aggregate: ratio {w['ratio']:.5f} is outside {PPL_REL_TOL}")
        if any(abs(r - 1.0) > WINDOW_REL_TOL for r in w["window_ratios"]):
            failures.append(f"wikitext_window: {w['worst_window']['id']} ratio "
                            f"{w['worst_window']['ratio']:.5f} is outside {WINDOW_REL_TOL}")
        if abs(c["ratio"] - 1.0) > CODE_REL_TOL:
            failures.append(f"code_aggregate: ratio {c['ratio']:.5f} is outside {CODE_REL_TOL}")
    verdict = "PASS" if not failures else "FAIL"
    first = failures[0] if failures else None
    summary = {"label": LABEL, "verdict": verdict, "first_failure": first, "failures": failures,
               "bars": {"wikitext_rel_tol": PPL_REL_TOL, "window_rel_tol": WINDOW_REL_TOL,
                        "code_rel_tol": CODE_REL_TOL, "target_rel": TARGET_REL},
               "sequences_sha256": payload["sha256"],
               "claim": "no table rung is claimed: the ladder has not run on Qwen4"}
    if stats is not None:
        for key in ("wikitext", "code"):
            s = {k: v for k, v in stats[key].items() if k != "window_ratios"}
            summary[key] = s
        summary["wikitext"]["target_met"] = abs(stats["wikitext"]["ratio"] - 1.0) <= TARGET_REL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "quality-summary.json", summary)
    rc = RC_OK if verdict == "PASS" else RC_FAIL
    _write_json(out / "verdict.json", {"rc": rc, "verdict": verdict, "first_failure": first})
    print(f"quality: {verdict}" + (f" ({first})" if first else ""))
    return rc


# --- record --------------------------------------------------------------------------------------
def cmd_record(args) -> int:
    capture = Path(args.capture)
    summary = _read_json(capture / "quality-summary.json")
    verdict = _read_json(capture / "verdict.json")
    cap_id = Path(args.cap_rel.rstrip("/")).name
    w, c = summary.get("wikitext"), summary.get("code")
    if args.log_line:
        figures = (f"; wikitext ratio {w['ratio']:.4f} over {w['windows']} windows, code ratio "
                   f"{c['ratio']:.4f} over {c['windows']} windows" if w and c else "")
        print(f"- {args.date} Qwen4 quality gate: record {LABEL}, verdict {summary['verdict']}, "
              f"capture {cap_id}{figures}; bars within {summary['bars']['wikitext_rel_tol']} on "
              f"WikiText-2 with every window inside {summary['bars']['window_rel_tol']} and within "
              f"{summary['bars']['code_rel_tol']} on code; no timing was taken.")
        return RC_OK
    env = _read_json(capture / "env.json")
    meta_path = capture / "corpus-meta.json"
    meta = _read_json(meta_path) if meta_path.exists() else None
    backend = gc.backend_line(env) + (f", image {args.image_digest}" if args.image_digest else "")
    lines = [f"# {LABEL}: perplexity of the packed engine against the bf16 oracle on WikiText-2 and code",
             f"Date: {args.date}",
             f"Capture: {args.cap_rel.rstrip('/')}/",
             "Command: the quality steps of tools/amd/gates_chain_qwen4.sh, as written in "
             "tools/amd/GATES-WINDOW.md",
             backend,
             f"Engine: QSA tile {env.get('block_m', gc.DECIDED_BLOCK_M)}, sequences scored in blocks of "
             f"at most {gc.GATE_SUB_BLOCK} tokens"]
    if meta:
        wm, cm = meta["wikitext"], meta["code"]
        lines += [f"Corpus wikitext: rows sha256 {wm['rows_sha256']}, ids sha256 {wm['ids_sha256']}, "
                  f"{wm['tokens_total']} tokens, {wm['windows_scored']} windows used of {wm['windows_available']}",
                  f"Corpus code: rows sha256 {cm['rows_sha256']}, ids sha256 {cm['ids_sha256']}, "
                  f"{cm['tokens_total']} tokens, {cm['windows_scored']} windows used; "
                  + ", ".join(f"{k} {v['files']} files and {v['tokens_scored']} tokens"
                              for k, v in cm["kinds"].items())]
    lines += ["", "| corpus | windows | scored tokens | PPL engine | PPL oracle | r - 1 | bar | ok |",
              "|---|---|---|---|---|---|---|---|"]
    if w and c:
        for name, s, bar in (("wikitext", w, summary["bars"]["wikitext_rel_tol"]),
                             ("code", c, summary["bars"]["code_rel_tol"])):
            lines.append(f"| {name} | {s['windows']} | {s['tokens']} | {s['ppl_engine']:.4f} | "
                         f"{s['ppl_oracle']:.4f} | {s['ratio'] - 1.0:+.5f} | {bar} | "
                         f"{abs(s['ratio'] - 1.0) <= bar} |")
        lines += ["", f"INFO worst WikiText-2 window {w['worst_window']['id']}: ratio "
                      f"{w['worst_window']['ratio']:.5f} against the per-window bar "
                      f"{summary['bars']['window_rel_tol']}; the +{TARGET_REL} target is "
                      f"{'met' if w['target_met'] else 'not met'}.",
                  f"INFO {summary['claim']}."]
    if verdict["verdict"] == "PASS":
        reason = ("the engine perplexity is inside every pre-registered bar of the oracle on WikiText-2 "
                  "(aggregate and each window) and on code; nothing was timed")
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
    cor = sub.add_parser("corpus")
    cor.add_argument("--wikitext-dir", required=True)
    cor.add_argument("--code-root", nargs="+", required=True)
    cor.add_argument("--out", required=True)
    eng = sub.add_parser("engine")
    gc.add_engine_args(eng)
    eng.add_argument("--sequences", required=True)
    jud = sub.add_parser("judge")
    jud.add_argument("--sequences", required=True)
    jud.add_argument("--engine", required=True)
    jud.add_argument("--oracle", required=True)
    jud.add_argument("--out", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--capture", required=True)
    rec.add_argument("--cap-rel", required=True)
    rec.add_argument("--date", required=True)
    rec.add_argument("--image-digest", default=None)
    rec.add_argument("--log-line", action="store_true")
    return parser


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES, environ=None,
         rows_pin=WIKITEXT_ROWS_SHA256, counts=None, code_source=None) -> int:
    import os
    environ = os.environ if environ is None else environ
    try:
        args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else RC_REFUSED
    try:
        if args.command == "plan":
            return cmd_plan(args, spec)
        if args.command == "corpus":
            return cmd_corpus(args, spec, rows_pin, counts, code_source)
        if args.command == "engine":
            return cmd_engine(args, spec, chunk_bytes, environ)
        if args.command == "judge":
            return cmd_judge(args, spec, counts)
        return cmd_record(args)
    except Refused as e:
        print(f"quality: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())
