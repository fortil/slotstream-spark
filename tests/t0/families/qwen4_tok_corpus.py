r"""Corpus and hard cases for the Qwen4 tokenizer tests: seeded, deterministic, stdlib only.

The alphabet draws from old Unicode blocks only: no letter, mark, digit or White_Space code
point was added to them between UCD 14 and UCD 16, so Python 3.12, the Oniguruma engine of the
installed tokenizers and tiktoken agree on their classes. HARD adds the known divergence and
edge cases: stdlib \s matches \x1c to \x1f where the Unicode White_Space set does not, U+180E,
U+200B and U+FEFF are format characters and not spaces, 'ſ folds to s under the (?i)
contraction group, decomposed accents are letter plus mark, and there are long single pieces.
"""
import random
import unicodedata

OLD_BLOCKS = ((0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF),
              (0x590, 0x5FF), (0x600, 0x6FF), (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF),
              (0x2000, 0x206F), (0x20A0, 0x20BF), (0x2100, 0x214F), (0x2190, 0x22FF),
              (0x3000, 0x30FF), (0x4E00, 0x9FA5), (0xAC00, 0xD7A3), (0xFF00, 0xFFEF),
              (0x1F300, 0x1F64F))

_excluded = ("Cn", "Cs", "Co")
_chars: list[str] = []
for _lo, _hi in OLD_BLOCKS:
    for _cp in range(_lo, _hi + 1):
        if unicodedata.category(chr(_cp)) not in _excluded:
            _chars.append(chr(_cp))
ALPHABET = "".join(_chars) + "\t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85"
del _chars, _excluded, _lo, _hi, _cp

HARD = [
    "he's",
    "HE'S",
    "he'st",
    "x'ſt",
    "'ll'd",
    '2026',
    '٣½Ⅷ',
    'é',
    '\u180e\u200b\ufeff\u200d',
    '!\x1c?',
    '\x1c\x1d x',
    '\xa0\u2028\u3000x',
    'tab\t\tx',
    'a\n\n  b',
    '\r\n\r\n',
    '<|endoftext|>',
    '<think>',
    'lists. <think>',
    'Reasoning effort is set to high.',
    # merge ties: every adjacent pair of the repeated pair holds the same minimum rank, so the
    # leftmost start merges first (the tiktoken rule); none of the three is itself a rank
    ']]]',
    'ttt',
    'nnn',
]

_WORDS = ["the", "model", "runs", "tokens", "stream", "cache", "window", "router",
          "lista", "usuario", "texto", "respuesta", "ventana", "peso", "capa",
          "experto", "plan", "salida", "turno", "orden"]
_CONTRACTIONS = ["'s", "'S", "'ſ", "'t", "'re", "'ve", "'m", "'ll", "'d"]
_DIGITS = "0123456789٣½Ⅷ"
_WHITESPACE_RUNS = [" ", "  ", "\t", "\t\t", "\n", "\n\n", "\r\n", "\xa0", "　", " \n"]


def texts(seed: int, n: int, max_len: int = 80) -> list[str]:
    """n seeded strings: mixed runs of alphabet characters, words with or without a leading
    space, contractions, digit runs and whitespace runs."""
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(n):
        pieces: list[str] = []
        size = 0
        while size < max_len:
            kind = rng.randrange(5)
            if kind == 0:
                piece = "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 6)))
            elif kind == 1:
                piece = (" " if rng.random() < 0.5 else "") + rng.choice(_WORDS)
            elif kind == 2:
                piece = rng.choice(_CONTRACTIONS)
            elif kind == 3:
                piece = "".join(rng.choice(_DIGITS) for _ in range(rng.randint(1, 4)))
            else:
                piece = rng.choice(_WHITESPACE_RUNS) * rng.randint(1, 2)
            pieces.append(piece)
            size += len(piece)
        out.append("".join(pieces))
    return out


LONG = ["a" * 300 + "b" * 300,
        "".join(chr(0x4E00 + (i * 7919) % 20902) for i in range(600)),
        " " * 1500 + "x",
        "\n" * 400]
