"""Launch geometry shared by the Triton launchers and their numpy twins.

Pure standard library: no numpy, no torch, so the twins (`qwen4_twin`,
`qwen4_twin_ops`) and the Mac tests import it with both blocked, while the
Triton launchers (`ple_rows6`, `qsa_tile`) use the same expressions. Every
offset here comes from the spec objects, never from a literal.
"""


def spec_offsets(spec) -> dict:
    """Word offsets of every record piece plus the kernel geometry, straight from the spec."""
    rec = spec.expert_record
    word = lambda name, kind: rec.piece(name, kind)[0] // 4
    return {
        "record_words": rec.bytes_total // 4,
        "up_words": word("up", "weight"),    # gate starts at word 0; up is the projection stride
        "down_words": word("down", "weight"),
        "sc": {"gate": word("gate", "scales"), "up": word("up", "scales"), "down": word("down", "scales")},
        "bi": {"gate": word("gate", "biases"), "up": word("up", "biases"), "down": word("down", "biases")},
        "ng": {"gate": spec.hidden_size // spec.group_size, "up": spec.hidden_size // spec.group_size,
               "down": spec.moe_intermediate // spec.group_size},
        "words_row": spec.hidden_size * 6 // 32,   # per-row packed words for gate/up (768)
        "words_row_down": spec.moe_intermediate * 6 // 32,  # for down (320)
        "rows_gate_up": spec.moe_intermediate,
        "rows_down": spec.hidden_size,
    }


def ngram_row_words(spec) -> dict:
    """int32 word fields of one n-gram table row: codes, then the bf16 scale and bias halves.

    Scales and biases travel as bf16 halves packed two per int32 word (the packer's canonical
    layout), so `groups` halves need `2 * groups // 2` extra words after the code words.
    Raises ValueError unless the code bytes and `2 * groups` are multiples of 4 (whole words).
    """
    values = spec.ngram_row_values
    bits = spec.ngram_bits
    groups = values // spec.group_size
    code_bytes = values * bits // 8
    if code_bytes % 4 or (2 * groups) % 4:
        raise ValueError(f"row fields are not whole words: code bytes {code_bytes}, "
                         f"scale+bias bytes {2 * groups}")
    return {"values": values, "groups": groups, "code_words": code_bytes // 4,
            "scale_word0": code_bytes // 4, "bias_word0": (code_bytes + 2 * groups) // 4,
            "row_words": (code_bytes + 4 * groups) // 4}


def ngram_word_offset(spec, row_id: int) -> int:
    """Word offset of a table row inside `ngram.bin`: `row_id * row_words` as a Python int.

    The real table holds 160,003,584 rows of 26 words, so the last row starts past 2**32:
    the product must stay a Python int, never an int32."""
    words = ngram_row_words(spec)["row_words"]
    if not 0 <= row_id < spec.ngram_rows:
        raise ValueError(f"row id {row_id} outside [0, {spec.ngram_rows})")
    return int(row_id) * int(words)


def next_power_of_2(n: int) -> int:
    if n < 1:
        raise ValueError(f"next_power_of_2 needs n >= 1, got {n}")
    return 1 << (n - 1).bit_length()


def qsa_block_m(group_size: int, block_m: int | None = None) -> int:
    """The BLOCK_M tile of a QSA launch: `next_power_of_2(group_size)` unless a tile is forced.

    A forced tile must be a power of two with `group_size <= block_m <= 64`: never below the
    group (rows would be dropped) and never above the largest tile the kernels specialize for.
    """
    default = next_power_of_2(group_size)
    if block_m is None:
        return default
    if block_m & (block_m - 1) or block_m < group_size or block_m > 64:
        raise ValueError(f"block_m must be a power of two in [{group_size}, 64], got {block_m}")
    return block_m


def q7_variants(spec) -> tuple[int, int]:
    """The two Q7 tiles: the vendored rule and the record's `max(16, ...)` fallback.

    The group is `num_attention_heads // num_key_value_heads`; ValueError when the division
    is not exact (the GQA group must be an integer head count)."""
    q, kv = spec.num_attention_heads, spec.num_key_value_heads
    if kv <= 0 or q % kv:
        raise ValueError(f"{q} query heads do not divide into {kv} kv heads")
    g = q // kv
    return next_power_of_2(g), max(16, next_power_of_2(g))
