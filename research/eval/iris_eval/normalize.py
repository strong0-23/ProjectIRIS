"""Text normalisation applied to ground truth and predictions before any text comparison.

Version ``iris-norm/2``. The steps, in order:

0. Formula markup (LaTeX) becomes the characters it prints (``mathtext``).
1. Unicode NFKC (folds ligatures, full-width forms, compatibility spaces, "..." for the ellipsis).
2. Map typographic variants to ASCII: curly and prime quotes to ``'`` / ``"``, every dash and the
   minus sign to ``-``.
3. Drop zero-width and control characters (except whitespace).
4. Dot leaders ("Introduction . . . . . . 5"), five dots or more, become one space: they are a ruled
   line drawn with dots, and no two sources count the dots alike.
5. Collapse every run of whitespace (including line breaks) to one space and trim.

Steps 0 and 4 are new in version 2 (docs/DECISIONS.md E28). Case, punctuation and diacritics are
kept: a reader that drops them is making an error.
"""

from __future__ import annotations

import re
import unicodedata

from .mathtext import plain_math

NORMALISATION_VERSION = "iris-norm/2"

_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "´": "'",
        "`": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "″": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "―": "-",
        "−": "-",
        "﹣": "-",
        "－": "-",
    }
)

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
_DOT_LEADER = re.compile(r"(?:[.\u00b7]\s*){5,}")
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Return ``text`` normalised by ``iris-norm/2``."""
    s = unicodedata.normalize("NFKC", plain_math(text))
    s = s.translate(_TRANSLATE)
    s = _ZERO_WIDTH.sub("", s)
    s = "".join(ch for ch in s if ch.isspace() or unicodedata.category(ch)[0] != "C")
    s = _DOT_LEADER.sub(" ", s)
    return _WS.sub(" ", s).strip()


def words(text: str) -> list[str]:
    """Normalise ``text`` and split it into whitespace-separated words."""
    n = normalize_text(text)
    return n.split(" ") if n else []


def has_digit(token: str) -> bool:
    """True when a token contains a digit (counted as a number for silent-error scoring)."""
    return any(ch.isdigit() for ch in token)
