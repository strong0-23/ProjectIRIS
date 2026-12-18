"""Pages where a reader got stuck and wrote the same words over and over (docs/DECISIONS.md E7).

A *repeat* is a sequence of 1 to ``MAX_PERIOD`` words that follows itself back to back; runs of
digits count as equal, so a loop with a counter ("item 1 item 2 item 3 ...") is found too. Its size
is the number of words after the first copy. Pages repeat words themselves (a table column of
zeros), so the longest repeat of the page's ground truth, text or table cells, is taken off first.
A page is flagged when ``MIN_EXTRA`` words or more are left.

The limit is fixed, not tuned per reader or page: one wrongly repeated table row or line stays
under it, a generation loop runs to hundreds or thousands of words.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

MAX_PERIOD = 100
MIN_EXTRA = 30
_DIGITS = re.compile(r"\d+")


@dataclass
class Repetition:
    repeated_words: int
    gt_repeated_words: int
    flag: bool


def longest_repeat(words: Sequence[str]) -> int:
    """Words in the longest back-to-back repeat, not counting its first copy."""
    ws = [_DIGITS.sub("0", w) for w in words]
    n = len(ws)
    best = 0
    for period in range(1, min(MAX_PERIOD, n // 2) + 1):
        run = 0
        for a, b in zip(ws, ws[period:], strict=False):
            if a == b:
                run += 1
                continue
            if run >= period and run > best:
                best = run
            run = 0
        if run >= period and run > best:
            best = run
    return best


def find_repetition(pred_words: Sequence[str], gt_words: Sequence[str]) -> Repetition:
    got = longest_repeat(pred_words)
    expected = longest_repeat(gt_words) if got >= MIN_EXTRA else 0
    return Repetition(got, expected, got - expected >= MIN_EXTRA)
