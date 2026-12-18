"""Fields found in text: is each ground-truth value somewhere in what the reader read?

Readers of the bake-off return text, not key-value pairs, so ``kv`` scores them all zero. This
metric asks the question that comes before extraction: of the page's ground-truth values (amounts,
totals, dates, item names ...), what share can be found in the reader's text (docs/DECISIONS.md E7)?

- **Amounts**: a value that is one number once currency, signs, brackets and ``%`` are taken off.
  It is found when the text has the same number: ``17,500`` = ``17500``, ``5.3`` = ``5.30``. The last
  separator followed by one or two digits is the decimal one, any other separates thousands.
- **Everything else** (names, dates, numbers with letters): letters and digits are compared, without
  case, spaces and punctuation, and must begin and end where words of the text do, so ``Tea`` is not
  found in ``Steak``.
- Every place in the text counts for one value only; long values choose first.
- A value with fewer than two letters or digits (a quantity of ``1``) would be found by chance on
  nearly any page. It is left out and counted in ``short_values``.

There is no partial credit: a name with one wrong letter or an amount with one wrong digit is not
found.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from .gt import Pair
from .normalize import normalize_text

MIN_CHARS = 2
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_RUN = re.compile(r"[^\W_]+")
_CURRENCY = r"[$€£¥₩₹₽฿₫₱]|(?:RP|IDR|USD|EUR|GBP|SGD|MYR|RM|S\$|US\$)(?![A-Za-z])"
_AMOUNT = re.compile(rf"(?:{_CURRENCY}|[-+()\s.:])*(\d+(?:[.,]\d+)*)(?:{_CURRENCY}|[-+()\s%])*", re.I)


@dataclass
class FieldsFound:
    gt_values: int
    found: int
    gt_amounts: int
    amounts_found: int
    short_values: int

    @property
    def rate(self) -> float | None:
        return self.found / self.gt_values if self.gt_values else None


def number(text: str) -> Decimal:
    """The value of a printed number: ``1,234.50`` -> 1234.50, ``17.500`` -> 17500."""
    cut = max(text.rfind("."), text.rfind(","))
    if cut >= 0 and len(text) - cut - 1 <= 2:
        return Decimal(re.sub(r"[.,]", "", text[:cut]) + "." + text[cut + 1:])
    return Decimal(re.sub(r"[.,]", "", text))


def amount(value: str) -> Decimal | None:
    """The number in ``value`` when it is nothing but one amount, else None."""
    m = _AMOUNT.fullmatch(normalize_text(value))
    return number(m[1]) if m else None


class _Text:
    """The reader's text as letter-and-digit runs; ``used`` marks characters already matched."""

    def __init__(self, text: str) -> None:
        norm = normalize_text(text)
        self.numbers = [number(m[0]) for m in _NUMBER.finditer(norm)]
        joined = ""
        self.starts: set[int] = set()
        self.ends: set[int] = set()
        for m in _RUN.finditer(norm.casefold()):
            self.starts.add(len(joined))
            joined += m[0]
            self.ends.add(len(joined))
        self.joined = joined
        self.used = bytearray(len(joined))

    def take_number(self, value: Decimal) -> bool:
        if value not in self.numbers:
            return False
        self.numbers.remove(value)
        return True

    def take_text(self, value: str) -> bool:
        at = self.joined.find(value)
        while at >= 0:
            end = at + len(value)
            if at in self.starts and end in self.ends and not any(self.used[at:end]):
                self.used[at:end] = b"\x01" * len(value)
                return True
            at = self.joined.find(value, at + 1)
        return False


def fields_found(pairs: Sequence[Pair], pred_lines: Sequence[str]) -> FieldsFound:
    text = _Text(" ".join(pred_lines))
    values: list[tuple[str, Decimal | None]] = []
    short = 0
    for p in pairs:
        plain = "".join(_RUN.findall(normalize_text(p.value).casefold()))
        if len(plain) < MIN_CHARS:
            short += 1
        else:
            values.append((plain, amount(p.value)))
    values.sort(key=lambda v: -len(v[0]))
    amounts = amounts_hit = hit = 0
    for plain, num in values:
        ok = text.take_text(plain) if num is None else text.take_number(num)
        hit += ok
        if num is not None:
            amounts += 1
            amounts_hit += ok
    return FieldsFound(len(values), hit, amounts, amounts_hit, short)
