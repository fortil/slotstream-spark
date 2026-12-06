"""Qwen4 verify: fresh, read-only, exhaustive, and the only writer of `manifest.json`.

Runs in its own process after the pack has exited (the Step incidents read back bytes the disk
did not hold from the same process and file descriptors, `familias-step-h3-pack.md`). Every
expert record, every resident tensor and every table row is decoded through point 1's consumer
codecs and compared with a fresh quantization of the checkpoint; the manifest is written only
on zero mismatches, and only after point 1's `check_manifest` accepts it. A verify with
mismatches writes `verify-report.json` and leaves the artifact without a manifest, which the
loader refuses. numpy only; torch is never imported here.
"""
import datetime
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families import pack_qwen4
from slotstream_spark.model.families.pack_qwen4 import (
    COPY_BLOCK, HASH_BLOCK, NGRAM_BLOCK_ROWS, ArtifactPaths, MemoryGuard, PackError,
    PackGeometry, PackIntegrityError, PackInputError, PackRefused, atomic_write_json,
    check_table, inventory, planned_sizes, quantize_rows, read_anchors, read_tensor_table,
    required_inputs, resident_entries, table_of, verify_sha256sums,
)
from slotstream_spark.model.families.qwen4_artifact import (
    check_manifest, check_residents_header, decode_ngram_rows, decode_record, manifest_template,
)
from slotstream_spark.model.mlx_ckpt import Checkpoint

MAX_REPORTED = 64
_REPORT_SLACK_BYTES = 2 << 20   # pack.json plus verify-report.json


def _read_st_header(path) -> tuple[int, dict]:
    """(header bytes length, raw JSON header) of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return n, header


def _hash_fd(fd: int, size: int, block: int = HASH_BLOCK) -> str:
    h = hashlib.sha256()
    off = 0
    while off < size:
        chunk = os.pread(fd, min(block, size - off), off)
        if not chunk:
            raise IOError(f"short read at {off} of {size} B")
        h.update(chunk)
        off += len(chunk)
    return h.hexdigest()


def verify(checkpoint_dir, out_dir, quantizer, geom: PackGeometry | None = None, *,
           sums_path, table_path, meminfo_path="/proc/meminfo", allow_buffered=False,
           allow_same_process=False, sums_pin: str = pack_qwen4.SUMS_SHA256, spec=QWEN4) -> dict:
    """Verify a packed artifact exhaustively against the checkpoint; write the manifest only
    on zero mismatches.

    Refuses (before opening any artifact file) when the memory guard refuses, when the output
    filesystem cannot hold the manifest or the report, when `manifest.json` already exists,
    when `pack.json` is missing or not a `packed` stage of this geometry and quantizer, or
    when a final's size differs from `pack.json`. Runs in a fresh process: a process that has
    run `pack()` is refused unless a test passes `allow_same_process=True`. `sums_pin` and
    `spec` default to the vendored pin and QWEN4; only the fixture tests pass another one.
    """
    geom = PackGeometry.qwen4() if geom is None else geom
    if pack_qwen4.PACK_RAN and not allow_same_process:
        raise PackError("verify refuses to run in the process that packed; run verify in a "
                        "fresh process (the Step pack read back bytes the disk did not hold)")
    checkpoint_dir = Path(checkpoint_dir)
    out_dir = Path(out_dir)
    guard = MemoryGuard(meminfo_path)
    guard.preflight()
    paths = ArtifactPaths(out_dir)
    if paths.manifest.exists():
        raise PackInputError(f"{paths.manifest} already exists; delete it to re-verify")
    if not paths.pack_json.exists():
        raise PackInputError(f"{paths.pack_json} is missing; nothing to verify")
    pack_json = json.loads(paths.pack_json.read_bytes())
    if pack_json.get("stage") != "packed":
        raise PackInputError(f"{paths.pack_json} stage is {pack_json.get('stage')!r}, "
                             f"expected 'packed'")
    if pack_json.get("geometry_digest") != geom.digest():
        raise PackInputError(f"{paths.pack_json} was packed with another geometry")
    if pack_json.get("quantizer") != quantizer.identity:
        raise PackInputError(f"{paths.pack_json} was packed with another quantizer "
                             f"{pack_json.get('quantizer')}")
    for name in pack_qwen4.ARTIFACT_FILES:
        want = pack_json["sizes"][name]
        got = paths.final(name).stat().st_size
        if got != want:
            raise PackInputError(f"{name} is {got} B, {paths.pack_json} says {want} B")
    # the three finals already sit on this filesystem; verify only ever writes manifest.json or
    # verify-report.json, so the margin is the report slack, not the planned size again
    st = os.statvfs(out_dir)
    free_bytes = st.f_bavail * st.f_frsize
    if free_bytes < _REPORT_SLACK_BYTES:
        raise PackRefused(f"the output filesystem holds {free_bytes} B free; verify writes only "
                          f"the manifest or the report and needs {_REPORT_SLACK_BYTES} B")
    sums_sha = verify_sha256sums(checkpoint_dir, sums_path, required_inputs(checkpoint_dir),
                                 sums_pin=sums_pin)
    if sums_sha != pack_json["source"]["sums_sha256"]:
        raise PackInputError(f"the sums file sha256 {sums_sha} differs from the one recorded "
                             f"in {paths.pack_json}")
    ck = Checkpoint(checkpoint_dir, allow_buffered=allow_buffered)
    fds = {}
    try:
        table = read_tensor_table(table_path)
        ck_table = table_of(ck)
        check_table(ck_table, table)
        inv = inventory(ck_table, geom)
        sizes = planned_sizes(inv, ck_table, geom)
        entries = resident_entries(inv, ck_table, geom)
        anchors = read_anchors(ck, inv, geom, quantizer)
        for name in pack_qwen4.ARTIFACT_FILES:
            fds[name] = os.open(paths.final(name), os.O_RDONLY)

        mismatches: list[dict] = []
        mismatch_total = 0

        def record(entry: dict) -> None:
            # counted on every difference, but at most MAX_REPORTED are kept, so a fully wrong
            # artifact cannot grow the report without bound
            nonlocal mismatch_total
            mismatch_total += 1
            if len(mismatches) < MAX_REPORTED:
                mismatches.append(entry)

        sha256: dict[str, str] = {}

        # --- experts: every record against a fresh quantization ----------------------
        record_bytes = sizes["record_bytes"]
        inter, hidden = geom.moe_intermediate, geom.hidden
        projections = 0
        for layer in range(geom.layers):
            gate_up, down = inv.experts[layer]
            for e in range(geom.experts):
                rid = layer * geom.experts + e
                blob = os.pread(fds["experts.bin"], record_bytes, rid * record_bytes)
                if len(blob) != record_bytes:
                    raise IOError(f"experts.bin: short read of record {rid}")
                got = decode_record(spec, np.frombuffer(blob, dtype=np.uint8))
                gu = np.frombuffer(ck.read_bytes(gate_up, start=e * 2 * inter * hidden * 2,
                                                 length=2 * inter * hidden * 2), np.uint16)
                gu = gu.reshape(2 * inter, hidden)
                dn = np.frombuffer(ck.read_bytes(down, start=e * hidden * inter * 2,
                                                 length=hidden * inter * 2), np.uint16)
                slices = {"gate": gu[:inter], "up": gu[inter:], "down": dn.reshape(hidden, inter)}
                for proj, w in slices.items():
                    q, sc, bi = quantize_rows(quantizer, w, geom.experts_bits, geom.group_size)
                    gq, gsc, gbi = got[proj]
                    projections += 1
                    for field, want, have in (("codes", q, gq), ("scales", sc, gsc),
                                              ("biases", bi, gbi)):
                        if not np.array_equal(want, have):
                            record({"unit": "experts", "layer": layer, "expert": e,
                                    "proj": proj, "field": field})
            layer_off = layer * sizes["layer_bytes"]
            h = hashlib.sha256()
            for off in range(layer_off, layer_off + sizes["layer_bytes"], HASH_BLOCK):
                h.update(os.pread(fds["experts.bin"],
                                  min(HASH_BLOCK, layer_off + sizes["layer_bytes"] - off), off))
            if h.hexdigest() != pack_json["experts_layer_sha256"][layer]:
                record({"unit": "experts", "layer": layer, "field": "layer_sha256"})
        sha256["experts.bin"] = _hash_fd(fds["experts.bin"], sizes["experts_bytes"])

        # --- residents: header, affine, raw, buffers ---------------------------------
        header_len, raw_header = _read_st_header(paths.final("residents.safetensors"))
        header_map = {k: (m["dtype"], tuple(m["shape"])) for k, m in raw_header.items()
                      if k != "__metadata__"}
        want_map = {key: (dtype, tuple(shape)) for _n, _p, key, dtype, shape in entries}
        # point 1's header check, the one the loader runs on open, runs on every verify. It is
        # enforced when the spec's resident set describes this checkpoint, which holds whenever
        # want_map equals resident_file_keys(spec) (the real spec over the real table); a
        # synthetic spec keeps the real model's resident set, which cannot describe a synthetic
        # checkpoint, so there the entries comparison right below is the enforced check.
        try:
            check_residents_header(header_map, spec)
        except ValueError as header_error:
            if qwen4_artifact.resident_file_keys(spec) == want_map:
                record({"unit": "residents", "field": "header", "detail": str(header_error)})
        if header_map != want_map:
            missing = sorted(set(want_map) - set(header_map))[:5]
            extra = sorted(set(header_map) - set(want_map))[:5]
            record({"unit": "residents", "field": "header_keys",
                    "missing": missing, "unexpected": extra})
        offsets = sorted((m["data_offsets"][0], m["data_offsets"][1])
                         for k, m in raw_header.items() if k != "__metadata__")
        pos = 0
        for b, e in offsets:
            if b != pos:
                record({"unit": "residents", "field": "header_hole", "at": pos})
                break
            pos = e
        if pos != sizes["resident_tensor_bytes"]:
            record({"unit": "residents", "field": "header_hole", "at": pos})
        residents = Checkpoint(paths.final("residents.safetensors"), allow_buffered=True)
        try:
            buffer_values = {suffix: values for suffix, values in geom.buffer_values}
            for idx, (name, part, key, dtype, shape) in enumerate(entries):
                info = residents.info(key)
                if info.dtype != dtype or tuple(info.shape) != tuple(shape):
                    record({"unit": "residents", "key": key, "field": "shape",
                            "got": [info.dtype, list(tuple(info.shape))]})
                    continue
                if part == "qwords":
                    _n2, _p2, s_key, _d2, s_shape = entries[idx + 1]
                    _n3, _p3, b_key, _d3, b_shape = entries[idx + 2]
                    rows = shape[0]
                    k = shape[1] * 32 // geom.residents_bits
                    gs = geom.group_size
                    w = np.frombuffer(ck.read_bytes(name), dtype=np.uint16).reshape(rows, k)
                    q, sc, bi = quantize_rows(quantizer, w, geom.residents_bits, gs)
                    # every key's byte length against the shape before any reshape: a header
                    # whose data_offsets were moved is a recorded mismatch, not a crash
                    want_len = {key: rows * k,
                                s_key: 2 * int(np.prod(s_shape, dtype=np.int64)),
                                b_key: 2 * int(np.prod(b_shape, dtype=np.int64))}
                    blobs: dict[str, bytes] = {}
                    wrong_length = False
                    for fkey, want_bytes in want_len.items():
                        blob = residents.read_bytes(fkey)
                        if len(blob) != want_bytes:
                            record({"unit": "residents", "key": fkey, "field": "length",
                                    "got": len(blob), "want": want_bytes})
                            wrong_length = True
                        else:
                            blobs[fkey] = blob
                    if wrong_length:
                        continue
                    gq = np.frombuffer(blobs[key], dtype=np.uint8).reshape(rows, k)
                    gsc = np.frombuffer(blobs[s_key], dtype="<u2").reshape(tuple(s_shape))
                    gbi = np.frombuffer(blobs[b_key], dtype="<u2").reshape(tuple(b_shape))
                    for field, want, have, fkey in (("qwords", q, gq, key),
                                                    ("qscales", sc, gsc, s_key),
                                                    ("qbiases", bi, gbi, b_key)):
                        if not np.array_equal(want, have):
                            record({"unit": "residents", "key": fkey, "field": field})
                elif part == "":
                    total = pack_qwen4.DTYPE_BYTES[dtype] * int(np.prod(shape, dtype=np.int64))
                    for off in range(0, total, COPY_BLOCK):
                        length = min(COPY_BLOCK, total - off)
                        if residents.read_bytes(key, off, length) != ck.read_bytes(name, off,
                                                                                   length):
                            record({"unit": "residents", "key": key,
                                    "field": "bytes", "offset": off})
                            break
                    if dtype == "I64":
                        values = next(v for suffix, v in buffer_values.items()
                                      if name.endswith(suffix))
                        got_values = np.frombuffer(residents.read_bytes(key), dtype=np.int64)
                        if not np.array_equal(got_values, np.array(values, dtype=np.int64)):
                            record({"unit": "residents", "key": key, "field": "buffer_values"})
        finally:
            residents.close()
        sha256["residents.safetensors"] = _hash_fd(
            fds["residents.safetensors"], pack_json["sizes"]["residents.safetensors"])

        # --- table: every row against a fresh quantization, plus the anchors ---------
        row_bytes = sizes["ngram_row_bytes"]
        values_bytes = geom.ngram_row_values * 2
        shard_hashes = []
        rows_seen = 0
        for s, name in enumerate(inv.ngram_shards):
            h = hashlib.sha256()
            shard_off = s * sizes["ngram_shard_bytes"]
            for r0 in range(0, geom.ngram_rows_per_shard, NGRAM_BLOCK_ROWS):
                r1 = min(r0 + NGRAM_BLOCK_ROWS, geom.ngram_rows_per_shard)
                blob = os.pread(fds["ngram.bin"], (r1 - r0) * row_bytes,
                                shard_off + r0 * row_bytes)
                if len(blob) != (r1 - r0) * row_bytes:
                    raise IOError(f"ngram.bin: short read of shard {s} rows {r0}..{r1}")
                h.update(blob)
                got = decode_ngram_rows(spec, np.frombuffer(blob, dtype=np.uint8)
                                        .reshape(r1 - r0, row_bytes))
                cblob = ck.read_bytes(name, start=r0 * values_bytes,
                                      length=(r1 - r0) * values_bytes)
                rows = np.frombuffer(cblob, dtype=np.uint16).reshape(r1 - r0,
                                                                     geom.ngram_row_values)
                q, sc, bi = quantize_rows(quantizer, rows, geom.ngram_bits, geom.group_size)
                rows_seen += r1 - r0
                # the block is compared whole first; only a differing block pays the per-row scan
                if not (np.array_equal(got[0], q) and np.array_equal(got[1], sc)
                        and np.array_equal(got[2], bi)):
                    for i in range(r1 - r0):
                        rid = shard_off // row_bytes + r0 + i
                        if not (np.array_equal(got[0][i], q[i])
                                and np.array_equal(got[1][i], sc[i])
                                and np.array_equal(got[2][i], bi[i])):
                            record({"unit": "ngram", "shard": s, "row": r0 + i, "id": rid,
                                    "field": "row"})
            if h.hexdigest() != pack_json["ngram_shard_sha256"][s]:
                record({"unit": "ngram", "shard": s, "field": "shard_sha256"})
            shard_hashes.append(h.hexdigest())
        for rid in sorted(anchors):
            q, sc, bi = anchors[rid]
            buf = os.pread(fds["ngram.bin"], row_bytes, rid * row_bytes)
            got = decode_ngram_rows(spec, np.frombuffer(buf, dtype=np.uint8).reshape(1, row_bytes))
            if not (np.array_equal(got[0][0], q) and np.array_equal(got[1][0], sc)
                    and np.array_equal(got[2][0], bi)):
                record({"unit": "ngram", "id": rid, "field": "anchor"})
        sha256["ngram.bin"] = _hash_fd(fds["ngram.bin"], sizes["ngram_bytes"])

        result = {
            "ok": mismatch_total == 0,
            "mismatches": mismatch_total,
            "first": mismatches[:MAX_REPORTED],
            "coverage": {"expert_projections": projections,
                         "residents_affine": len(inv.affine),
                         "residents_raw": len(inv.raw_bf16),
                         "buffers": len(inv.buffers),
                         "ngram_rows": rows_seen,
                         "anchors": len(anchors)},
            "sha256": sha256,
        }
        if result["ok"]:
            manifest = manifest_template(spec, geom.chunk_bytes)
            manifest["source_index_sha256"] = pack_json["source"]["index_sha256"]
            manifest["verify_failures"] = 0
            manifest["experts"]["layer_sha256"] = list(pack_json["experts_layer_sha256"])
            manifest["residents"]["sha256"] = sha256["residents.safetensors"]
            manifest["ngram"]["shard_sha256"] = shard_hashes
            manifest["info"] = {
                "coverage": result["coverage"],
                "sha256": sha256,
                "pack": {"geometry_digest": pack_json["geometry_digest"],
                         "quantizer": pack_json["quantizer"]},
                "source": pack_json["source"],
                "sums_sha256": sums_sha,
                "inventory": pack_json["inventory"],
                "verified_utc": datetime.datetime.now(datetime.timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            try:
                check_manifest(manifest, spec, geom.chunk_bytes)
            except ValueError as e:
                raise PackIntegrityError(f"the manifest is not valid: {e}") from e
            paths.report.unlink(missing_ok=True)      # a stale report is not evidence
            atomic_write_json(paths.manifest, manifest)
        else:
            atomic_write_json(paths.report, result)
        return result
    finally:
        for fd in fds.values():
            os.close(fd)
        ck.close()
