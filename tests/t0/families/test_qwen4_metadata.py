"""The vendored Qwen4-35B-A3B checkpoint metadata: integrity checks that need no weights.

The folder holds the small files of the pinned revision. `SHA256SUMS` is the manifest of the whole
download (55 files, the 33 shards included) and passes only against a full download; the 17 files of
it that are vendored here must match, and the model card matches under its local name `MODEL_CARD.md`.
`SHA256SUMS.vendored` covers this folder as it is kept."""
import csv
import hashlib
import json
from pathlib import Path

META = Path(__file__).resolve().parents[3] / "third_party" / "qwen4-35b-a3b-metadata"
DTYPE_BYTES = {"BF16": 2, "I64": 8}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    lines = (META / name).read_text().splitlines()
    return {line.split("  ", 1)[1].strip(): line.split("  ", 1)[0] for line in lines if line.strip()}


def test_revision_file_names_the_pin():
    revision = (META / "REVISION").read_text().split()
    assert revision[:2] == ["Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920"]


def test_vendored_folder_matches_its_own_manifest():
    sums = _sums("SHA256SUMS.vendored")
    present = sorted(str(p.relative_to(META)) for p in META.rglob("*")
                     if p.is_file() and p.name != "SHA256SUMS.vendored")
    assert sorted(sums) == present
    for rel, digest in sums.items():
        assert _sha256(META / rel) == digest, rel


def test_upstream_manifest_lists_the_whole_download():
    sums = _sums("SHA256SUMS")
    assert len(sums) == 55
    assert len([rel for rel in sums if rel.endswith(".safetensors")]) == 33
    vendored = sorted(rel for rel in sums if (META / rel).is_file() and rel != "README.md")
    assert len(vendored) == 17
    assert "tiktoken.model" in vendored
    for rel in vendored:
        assert _sha256(META / rel) == sums[rel], rel
    assert _sha256(META / "MODEL_CARD.md") == sums["README.md"], "the model card was README.md upstream"
    assert _sha256(META / "README.md") != sums["README.md"], "the local README is not the model card"


def test_shard_index_and_tensor_table_agree():
    index = json.loads((META / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    rows = list(csv.DictReader((META / "tensors.csv").open()))
    assert len(rows) == len(weight_map) == 1_466
    assert {r["name"]: r["shard"] for r in rows} == weight_map
    assert len(set(weight_map.values())) == 33
    assert index["metadata"]["total_size"] == sum(int(r["bytes"]) for r in rows) == 113_646_523_896
    for r in rows:
        shape = [int(n) for n in r["shape"].split("x")]
        product = 1
        for n in shape:
            product *= n
        assert product == int(r["numel"]) and int(r["numel"]) * DTYPE_BYTES[r["dtype"]] == int(r["bytes"]), r["name"]
    by_shard = {}
    for r in rows:
        by_shard.setdefault(r["shard"], []).append(r)
    for shard, items in by_shard.items():
        end = 0
        for r in sorted(items, key=lambda r: int(r["data_begin"])):
            assert int(r["data_begin"]) == end, (shard, r["name"])
            assert int(r["data_end"]) - int(r["data_begin"]) == int(r["bytes"])
            end = int(r["data_end"])
        header = {int(r["file_offset"]) - 8 - int(r["data_begin"]) for r in items}
        assert len(header) == 1, "one header length per shard"
        assert (8 + header.pop() + end) % 8 == 0, shard
