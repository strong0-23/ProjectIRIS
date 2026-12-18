"""Silent errors (docs/DECISIONS.md E3): output that is wrong and not marked as doubtful.

An output element is *visible* when it is flagged (its own, its line's or its block's ``flags``)
or its confidence is below the threshold; otherwise it is presented as fact. A wrong element
that is not visible is a **silent error**. Wrong output is counted against the ground-truth element it
stands for, so no silent rate can exceed 100%; output that stands for nothing in the ground truth
(invented or repeated text) is *extra* and counted apart (E7, amended).

Words. The predicted words (in the order produced by ``textmetrics``) are aligned to the
ground-truth words by word-level Levenshtein edit operations:

- a predicted word that replaces a ground-truth word is *wrong*;
- a predicted word that is inserted is *extra*: it matches no ground-truth word;
- a ground-truth word that is deleted is *missed*: an omission no flag can be attached to,
  reported separately as ``missed_words``;
- a correct word that is visible is a *false flag* (a doubt that cost the user a glance for
  nothing).

Numbers. The same for ground-truth tokens with a digit: wrong when replaced. A predicted token with a
digit that is inserted, or stands where the ground truth has a word without one, is an *extra number*.

Cells. For each matched table pair, predicted cells are compared with the ground-truth cell at the
same (row, col) anchor; the first predicted cell there is wrong when its normalised text differs.
Predicted cells with text at any other place, or in a table that matches none, are *extra*.

Rates (``score.aggregate``): wrong, silent and missed over ground-truth elements; extra over
predicted elements.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from .docmodel import PredWord
from .gt import Table
from .kv import visible
from .normalize import has_digit, normalize_text


@dataclass
class WordSilent:
    gt_words: int
    pred_words: int
    wrong_words: int
    silent_words: int
    missed_words: int
    extra_words: int
    silent_extra_words: int
    false_flags: int
    gt_numbers: int
    wrong_numbers: int
    silent_numbers: int
    extra_numbers: int


def word_silent_errors(gt_words: list[str], pred_words: list[PredWord], threshold: float) -> WordSilent:
    ops = Levenshtein.editops(gt_words, [w.text for w in pred_words])
    wrong: set[int] = set()
    extra: set[int] = set()
    missed = 0
    wrong_num: set[int] = set()
    extra_num = 0
    for op in ops:
        if op.tag == "replace":
            wrong.add(op.dest_pos)
            if has_digit(gt_words[op.src_pos]):
                wrong_num.add(op.dest_pos)
            elif has_digit(pred_words[op.dest_pos].text):
                extra_num += 1
        elif op.tag == "insert":
            extra.add(op.dest_pos)
            extra_num += has_digit(pred_words[op.dest_pos].text)
        elif op.tag == "delete":
            missed += 1
    seen = {i for i, w in enumerate(pred_words) if visible(w.confidence, w.flagged, threshold)}
    return WordSilent(
        gt_words=len(gt_words),
        pred_words=len(pred_words),
        wrong_words=len(wrong),
        silent_words=len(wrong - seen),
        missed_words=missed,
        extra_words=len(extra),
        silent_extra_words=len(extra - seen),
        false_flags=len(seen - wrong - extra),
        gt_numbers=sum(1 for w in gt_words if has_digit(w)),
        wrong_numbers=len(wrong_num),
        silent_numbers=len(wrong_num - seen),
        extra_numbers=extra_num,
    )


@dataclass
class CellSilent:
    gt_cells: int
    pred_cells: int
    wrong_cells: int
    silent_cells: int
    extra_cells: int
    silent_extra_cells: int


def cell_silent_errors(
    gt: Sequence[Table], pred: Sequence[Table], pairs: list[tuple[int, int]], threshold: float
) -> CellSilent:
    wrong = silent = extra = silent_extra = 0
    gt_of = {j: i for i, j in pairs}
    for j, t in enumerate(pred):
        left = {(c.row, c.col): normalize_text(c.text) for c in gt[gt_of[j]].cells} if j in gt_of else {}
        for c in t.cells:
            text = normalize_text(c.text)
            hidden = not visible(c.confidence, c.flagged, threshold)
            expected = left.pop((c.row, c.col), None)  # a place counts once
            if expected is None:
                extra += bool(text)
                silent_extra += bool(text) and hidden
            elif expected != text:
                wrong += 1
                silent += hidden
    return CellSilent(
        gt_cells=sum(len(t.cells) for t in gt),
        pred_cells=sum(len(t.cells) for t in pred),
        wrong_cells=wrong,
        silent_cells=silent,
        extra_cells=extra,
        silent_extra_cells=silent_extra,
    )
