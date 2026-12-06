# SPDX-License-Identifier: Apache-2.0
# Split pattern and special-token slots from the Apache-2.0 tokenization_qwen4.py vendored in
# third_party/qwen4-35b-a3b-metadata/ (The Qwen Team and The HuggingFace Inc. team); the byte
# pair merge and the special-token split follow tiktoken (MIT, Copyright (c) 2022 OpenAI,
# Shantanu Jain), written from the algorithm and not linked; see THIRD_PARTY_NOTICES.md.
r"""The reference Qwen4 tokenizer: text to ids and ids to text over the vendored tiktoken.model.

Role: this is the reference tokenizer of the Qwen4 build phase (point 4). The engine and the
parity harness deliberately do not use it (they take token ids); this module is not the serving
path. It is a standard-library port of the upstream tiktoken path of tokenization_qwen4.py, so
the goldens of the vendored encoder run without tiktoken, transformers or torch installed.

Fidelity rules, each with its upstream source:
- Ranks: one base64 token and its rank per line, ranks contiguous from 0, 248,044 base tokens
  [tiktoken load_tiktoken_bpe; tokenization_qwen4.py:62-64].
- Specials: ids 248,044 to 248,319, named by added_tokens_decoder of tokenizer_config.json and
  `<|reserved_token_{id}|>` otherwise; the 248,320 vocabulary size is enforced
  [tokenization_qwen4.py:56-80].
- Split: the upstream pat_str, translated to the standard library re (see the Unicode note
  below), leftmost-first with backtracking [tokenization_qwen4.py:32-40].
- Encode: a whole piece found in the ranks is one id, otherwise the lowest-rank adjacent pair
  merges first, leftmost on ties; with allow_special=True every one of the 276 specials is
  recognized and the ordinary text between matches is encoded as separate strings, with
  allow_special=False they are ordinary text [tiktoken src/lib.rs; tokenization_qwen4.py:170-179].
- Decode: the bytes of each id joined, specials as their UTF-8 strings, then UTF-8 with
  "replace"; text with lone surrogates first goes through UTF-16 with "surrogatepass" and
  then "replace" [tiktoken tiktoken/core.py].
- No BOS is prepended: tokenizer_config.json sets add_bos_token false.

Three EOS notions stay apart and each test ties them: the tokenizer eos `<|im_end|>` (248,046,
end of a chat turn, QWEN4.im_end_token), the hash EOS `<|endoftext|>` (248,044, QWEN4.ngram_eos,
the PLE reset, also the pad id and the bos_token id of the checkpoint), and the stop list
(248,046, 248,044) of generation_config.json, which is QWEN4.eos_ids. bos_id is None.

Unicode note: the `\p{L}`, `\p{M}` and `\p{N}` classes are built from this interpreter's
unicodedata and `\s` from the Unicode White_Space set, while tiktoken 0.14.0 splits with UCD 16
through the Rust regex crate; UNICODE_VERSION names what ran here. Letters, marks or digits
assigned in a later UCD can split differently; the declared tiktoken cross-check is the
executable check wherever tiktoken is installed.
"""

import base64
import functools
import hashlib
import heapq
import json
import re
import unicodedata
from pathlib import Path

from slotstream_spark.model.families.qwen4 import QWEN4

ROOT = Path(__file__).resolve().parents[3]
META_DIR = ROOT / "third_party" / "qwen4-35b-a3b-metadata"
RANKS_FILE = "tiktoken.model"
CONFIG_FILE = "tokenizer_config.json"
TIKTOKEN_MODEL_SHA256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
TOKENIZER_CONFIG_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"
NUM_BASE_TOKENS = 248_044
NUM_RESERVED_SPECIAL_TOKENS = 276
N_VOCAB = NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS


class TokenizerFileMismatch(ValueError):
    """A tokenizer file does not hash to its pinned value."""


def load_ranks(data: bytes) -> tuple[dict[bytes, int], list[bytes]]:
    """Parse a tiktoken.model byte stream: one base64 token and its rank per line.

    Returns the rank table and the token bytes in rank order. Empty lines are skipped and the
    1-based line numbers in the refusals count non-empty lines, the way the file is written:
    ranks must be contiguous from 0 and the token bytes must not repeat."""
    ranks: dict[bytes, int] = {}
    ordered: list[bytes] = []
    lineno = 0
    for raw_line in data.splitlines():
        if not raw_line:
            continue
        lineno += 1
        try:
            line = raw_line.decode("ascii")
        except UnicodeDecodeError:
            raise ValueError(f"rank line {lineno}: not ascii") from None
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"rank line {lineno}: expected 'token rank', got {line!r}")
        token, rank_text = parts
        try:
            token_bytes = base64.b64decode(token, validate=True)
        except Exception as error:
            raise ValueError(f"rank line {lineno}: token is not base64: {error}") from None
        try:
            rank = int(rank_text)
        except ValueError:
            raise ValueError(f"rank line {lineno}: rank is not an int: {rank_text!r}") from None
        if rank != len(ordered):
            raise ValueError(f"rank line {lineno}: expected rank {len(ordered)}, got {rank}")
        if token_bytes in ranks:
            raise ValueError(f"rank line {lineno}: token bytes repeat an earlier line")
        ranks[token_bytes] = rank
        ordered.append(token_bytes)
    return ranks, ordered


def load_specials(config: dict) -> dict[str, int]:
    """The 276 special slots from the tokenizer config: the name of every
    added_tokens_decoder entry by its id, `<|reserved_token_{id}|>` for the rest."""
    known: dict[int, str] = {}
    for token_id, token in (config.get("added_tokens_decoder") or {}).items():
        content = token.get("content") if isinstance(token, dict) else str(token)
        known[int(token_id)] = content
    specials: dict[str, int] = {}
    for token_id in range(NUM_BASE_TOKENS, NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS):
        specials[known.get(token_id, f"<|reserved_token_{token_id}|>")] = token_id
    return specials


def _token_name(value) -> str | None:
    """The plain name of a config token entry: null, a string, or an AddedToken dict."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value["content"]
    return str(value)


@functools.lru_cache(maxsize=1)
def _vendored_tokenizer() -> "Qwen4Tokenizer":
    return Qwen4Tokenizer.from_dir(META_DIR)


class Qwen4Tokenizer:
    """The reference tokenizer over parsed ranks and special slots.

    The constructor fails closed: the rank count and contiguity, the exact special id range,
    the vocabulary size against QWEN4 and the eos, pad and bos names against the specials are
    all checked, and every refusal names its field, the way the engine lock refuses a
    template that differs from its hash."""

    def __init__(self, ranks: dict[bytes, int], specials: dict[str, int], *,
                 bos_token: str | None, eos_token: str, pad_token: str):
        if NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS != QWEN4.vocab_size:
            raise ValueError(
                f"vocab_size: {NUM_BASE_TOKENS} + {NUM_RESERVED_SPECIAL_TOKENS} must equal "
                f"QWEN4.vocab_size, got {QWEN4.vocab_size}")
        if len(ranks) != NUM_BASE_TOKENS:
            raise ValueError(f"ranks: expected {NUM_BASE_TOKENS} entries, got {len(ranks)}")
        if sorted(ranks.values()) != list(range(len(ranks))):
            raise ValueError("ranks: rank values must be 0..n-1 with no gaps or repeats")
        want_ids = set(range(NUM_BASE_TOKENS, NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS))
        if set(specials.values()) != want_ids:
            raise ValueError(
                f"specials: special ids must be exactly {NUM_BASE_TOKENS}.."
                f"{NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS - 1}")
        for role, name in (("bos_token", bos_token), ("eos_token", eos_token),
                           ("pad_token", pad_token)):
            if name is not None and name not in specials:
                raise ValueError(f"{role}: {name!r} is not a special token")
        self._ranks = dict(ranks)
        self._special_tokens = dict(specials)
        self._id_by_special = dict(specials)
        self._special_by_id = {token_id: name for name, token_id in specials.items()}
        self._special_re: re.Pattern | None = None
        self.num_base_tokens = len(ranks)
        self.n_vocab = N_VOCAB
        self.bos_id = None if bos_token is None else self._id_by_special[bos_token]
        self.eos_id = self._id_by_special[eos_token]
        self.pad_id = self._id_by_special[pad_token]
        self._bytes_by_id: list[bytes] = [b""] * self.n_vocab
        for token_bytes, rank in ranks.items():
            self._bytes_by_id[rank] = token_bytes
        for token_id in range(NUM_BASE_TOKENS, self.n_vocab):
            self._bytes_by_id[token_id] = self._special_by_id[token_id].encode("utf-8")

    @property
    def special_tokens(self) -> dict[str, int]:
        """A copy of the special name to id table."""
        return dict(self._special_tokens)

    @classmethod
    def from_dir(cls, meta_dir, *, check_hashes: bool = True) -> "Qwen4Tokenizer":
        """Load the ranks and the tokenizer config from a metadata folder.

        With check_hashes (the default) each file must hash to its pinned value or the load
        fails with TokenizerFileMismatch naming the file, the got and the want."""
        meta_dir = Path(meta_dir)
        ranks_path = meta_dir / RANKS_FILE
        config_path = meta_dir / CONFIG_FILE
        ranks_data = ranks_path.read_bytes()
        config_data = config_path.read_bytes()
        if check_hashes:
            for path, data, want in ((ranks_path, ranks_data, TIKTOKEN_MODEL_SHA256),
                                     (config_path, config_data, TOKENIZER_CONFIG_SHA256)):
                got = hashlib.sha256(data).hexdigest()
                if got != want:
                    raise TokenizerFileMismatch(
                        f"{path.name}: sha256 {got} differs from the pinned {want}")
        config = json.loads(config_data.decode("utf-8"))
        ranks, _ = load_ranks(ranks_data)
        return cls(ranks, load_specials(config),
                   bos_token=_token_name(config.get("bos_token")),
                   eos_token=_token_name(config.get("eos_token")),
                   pad_token=_token_name(config.get("pad_token")))

    @classmethod
    def vendored(cls) -> "Qwen4Tokenizer":
        """The tokenizer over the vendored metadata folder, loaded once per process."""
        return _vendored_tokenizer()

    def _check_id(self, token_id) -> None:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"token id is not an int: {token_id!r}")
        if not 0 <= token_id < self.n_vocab:
            raise ValueError(f"token id outside [0, {self.n_vocab}): {token_id}")

    def _ids(self, token_ids) -> list[int]:
        if isinstance(token_ids, bool) or not isinstance(token_ids, int):
            if isinstance(token_ids, (str, bytes)):
                raise ValueError(f"token id is not an int: {token_ids!r}")
            try:
                ids = list(token_ids)
            except TypeError:
                raise ValueError(f"token ids must be an int or a list of ints: "
                                 f"{token_ids!r}") from None
            for token_id in ids:
                self._check_id(token_id)
            return ids
        self._check_id(token_ids)
        return [token_ids]

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """The raw bytes one id stands for; specials decode to their UTF-8 strings."""
        self._check_id(token_id)
        return self._bytes_by_id[token_id]

    def decode_bytes(self, token_ids) -> bytes:
        """The joined bytes of the ids, without any UTF-8 decoding."""
        return b"".join(self.decode_single_token_bytes(token_id)
                        for token_id in self._ids(token_ids))

    def decode(self, token_ids) -> str:
        """The text of the ids: bytes joined, then UTF-8 with errors="replace"."""
        return self.decode_bytes(token_ids).decode("utf-8", errors="replace")

    def split(self, text: str) -> list[str]:
        """The pieces ordinary text splits into under the upstream pattern."""
        return [match.group(0) for match in _split_regex().finditer(text)]

    def _merge(self, piece: bytes) -> list[int]:
        """Rank BPE over one piece: the lowest-rank adjacent pair merges first, leftmost on
        ties (the tiktoken semantics, one heap algorithm for every piece length).

        The parts live in a doubly linked list over start offsets: part_end[start] is the end
        of the part starting there and pair_rank[start] the rank of that part joined with the
        next one, or absent when the join is not a rank. A min-heap holds every present pair;
        stale entries are skipped when the start was absorbed or its stored rank moved on."""
        ranks = self._ranks
        if len(piece) == 1:
            return [ranks[piece]]
        size = len(piece)
        part_end = list(range(1, size + 1))
        prev = list(range(-1, size - 1))
        nxt = list(range(1, size + 1))
        nxt[-1] = -1
        alive = [True] * size
        pair_rank: dict[int, int] = {}
        heap: list[tuple[int, int]] = []

        def pair_of(start: int) -> int | None:
            following = nxt[start]
            if following == -1:
                return None
            return ranks.get(piece[start:part_end[following]])

        for start in range(size - 1):
            rank = pair_of(start)
            if rank is not None:
                pair_rank[start] = rank
                heapq.heappush(heap, (rank, start))
        while heap:
            rank, start = heapq.heappop(heap)
            if not alive[start] or pair_rank.get(start) != rank:
                continue
            join = nxt[start]
            alive[join] = False
            part_end[start] = part_end[join]
            nxt[start] = nxt[join]
            if nxt[join] != -1:
                prev[nxt[join]] = start
            del pair_rank[start]
            joined = pair_of(start)
            if joined is not None:
                pair_rank[start] = joined
                heapq.heappush(heap, (joined, start))
            before = prev[start]
            if before != -1:
                pair_rank.pop(before, None)
                before_rank = pair_of(before)
                if before_rank is not None:
                    pair_rank[before] = before_rank
                    heapq.heappush(heap, (before_rank, before))
        return [ranks[piece[start:part_end[start]]] for start in range(size) if alive[start]]

    @staticmethod
    def _fix_surrogates(text: str) -> str:
        """Lone surrogates go through UTF-16 with surrogatepass and replace, the tiktoken
        fix-up, so a broken string encodes instead of raising."""
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        return text

    def encode_ordinary(self, text: str) -> list[int]:
        """The ids of text where every special string is ordinary text."""
        ids: list[int] = []
        for piece in self.split(self._fix_surrogates(text)):
            raw = piece.encode("utf-8")
            rank = self._ranks.get(raw)
            if rank is not None:
                ids.append(rank)
            else:
                ids.extend(self._merge(raw))
        return ids

    def _special_pattern(self) -> re.Pattern:
        """Every special string as one regex, longest first, compiled once."""
        if self._special_re is None:
            names = sorted(self._special_tokens, key=len, reverse=True)
            self._special_re = re.compile("|".join(re.escape(name) for name in names))
        return self._special_re

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """The ids of one segment: with allow_special every special string becomes its id and
        the runs between matches encode as their own strings; without it they stay text."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        text = self._fix_surrogates(text)
        if not allow_special:
            return self.encode_ordinary(text)
        ids: list[int] = []
        pos = 0
        for match in self._special_pattern().finditer(text):
            ids.extend(self.encode_ordinary(text[pos:match.start()]))
            ids.append(self._id_by_special[match.group(0)])
            pos = match.end()
        ids.extend(self.encode_ordinary(text[pos:]))
        return ids

    def encode(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        """The engine call shape: specials by default, plain text with allow_special_tokens
        False; the upstream default the vendored encoder relies on."""
        return self.tokenize_segment(text, allow_special=allow_special_tokens)


# --- the split pattern and its standard-library translation (upstream pat_str) --------------
# The seven fragments are copied verbatim from tokenization_qwen4.py:33-39; _translate
# rewrites exactly the escapes they use and refuses every other one, so an upstream pattern
# change cannot be mistranslated silently.

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
Qwen4Tokenizer.pat_str = PAT_STR

# The Unicode White_Space set, the meaning the Rust regex crate gives \s and stdlib re does
# not (stdlib \s also matches \x1c to \x1f).
WHITE_SPACE = ((0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680),
               (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F),
               (0x3000, 0x3000))
UNICODE_VERSION = unicodedata.unidata_version


@functools.lru_cache(maxsize=None)
def _category_ranges(letter: str) -> tuple[tuple[int, int], ...]:
    """The code point ranges whose Unicode general category starts with the letter."""
    ranges: list[tuple[int, int]] = []
    start = None
    for code_point in range(0x110000):
        if unicodedata.category(chr(code_point))[0] == letter:
            if start is None:
                start = code_point
        elif start is not None:
            ranges.append((start, code_point - 1))
            start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))
    return tuple(ranges)


def _class_body(ranges: tuple[tuple[int, int], ...]) -> str:
    """The ranges as one character class body of \\U escapes."""
    parts: list[str] = []
    for lo, hi in ranges:
        if lo == hi:
            parts.append(f"\\U{lo:08X}")
        else:
            parts.append(f"\\U{lo:08X}-\\U{hi:08X}")
    return "".join(parts)


def _translate(pat: str) -> str:
    """Rewrite the upstream escapes this pattern uses into stdlib re syntax.

    \\p{L}, \\p{M} and \\p{N} become the explicit category ranges, \\s the White_Space set
    and \\S its negation; \\r and \\n pass through. Anything else is a refusal, not a guess."""
    out: list[str] = []
    inside_class = False
    i = 0
    while i < len(pat):
        char = pat[i]
        if char == "\\":
            if i + 1 >= len(pat):
                raise ValueError(f"pattern escape without a character at {i}")
            nxt = pat[i + 1]
            if nxt == "p" and pat[i + 2:i + 3] == "{":
                close = pat.find("}", i + 3)
                if close < 0:
                    raise ValueError(f"pattern \\p without a closing brace at {i}")
                prop = pat[i + 3:close]
                if prop not in ("L", "M", "N"):
                    raise ValueError(f"pattern escape \\p{{{prop}}} is not translated")
                body = _class_body(_category_ranges(prop))
                out.append(body if inside_class else f"[{body}]")
                i = close + 1
                continue
            if nxt == "s":
                body = _class_body(WHITE_SPACE)
                out.append(body if inside_class else f"[{body}]")
                i += 2
                continue
            if nxt == "S":
                if inside_class:
                    raise ValueError("pattern escape \\S inside a class is not translated")
                out.append(f"[^{_class_body(WHITE_SPACE)}]")
                i += 2
                continue
            if nxt in ("r", "n"):
                out.append(pat[i:i + 2])
                i += 2
                continue
            raise ValueError(f"pattern escape \\{nxt} is not translated")
        if char == "[":
            inside_class = True
        elif char == "]":
            inside_class = False
        out.append(char)
        i += 1
    return "".join(out)


@functools.lru_cache(maxsize=1)
def _split_regex() -> re.Pattern:
    return re.compile(_translate(PAT_STR))
