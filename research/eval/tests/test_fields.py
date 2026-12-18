from decimal import Decimal

import pytest

from iris_eval.fields import amount, fields_found, number
from iris_eval.gt import Pair


def P(*values: str) -> list[Pair]:
    return [Pair(None, None, v) for v in values]


@pytest.mark.parametrize(("printed", "value"), [
    ("12.50", "12.5"), ("17,500", "17500"), ("17.500", "17500"), ("1,234.50", "1234.5"), ("1.234,50", "1234.5"),
    ("10,70", "10.7"), ("91000", "91000"), ("0.00", "0"),
])
def test_number(printed: str, value: str) -> None:
    assert number(printed) == Decimal(value)


def test_amount_is_one_number_with_currency_and_signs_only() -> None:
    for printed in ("123.68 EUR", "$123.68", "(-) 123.68", "Rp. 123.68"):
        assert amount(printed) == Decimal("123.68")
    assert amount("7%") == 7
    for other in ("16-May-2000", "2 x 5", "INVOICE # 7", "NASI 12", "Tea"):
        assert amount(other) is None


def test_amounts_match_by_value_and_names_by_letters() -> None:
    f = fields_found(P("17500", "5.3", "Y.B.BAT", "JASMINE MT ( L )"),
                     ["y.b. bat 17,500", "Jasmine MT (L)", "discount -5.30"])
    assert (f.gt_values, f.found, f.gt_amounts, f.amounts_found, f.short_values) == (4, 4, 2, 2, 0)
    assert f.rate == 1.0


def test_one_wrong_digit_or_letter_is_not_found() -> None:
    f = fields_found(P("12.50", "Green Tea"), ["Green Toa 12.80 112.50 12.505"])
    assert (f.found, f.amounts_found) == (0, 0)


def test_values_match_whole_words_only() -> None:
    assert fields_found(P("Tea"), ["Steak Teapot"]).found == 0
    assert fields_found(P("Tea"), ["(Tea)"]).found == 1


def test_every_place_counts_once_and_long_values_choose_first() -> None:
    assert fields_found(P("91000", "91000"), ["Total 91,000"]).found == 1
    assert fields_found(P("91000", "91000"), ["Total 91,000 Cash 91,000"]).found == 2
    f = fields_found(P("Tea", "Green Tea"), ["Green Tea"])
    assert f.found == 1
    assert fields_found(P("Tea", "Green Tea"), ["Green Tea", "Tea"]).found == 2


def test_short_values_are_left_out_not_counted_as_found() -> None:
    f = fields_found(P("1", "x", "(-)"), ["1 x"])
    assert (f.gt_values, f.found, f.short_values) == (0, 0, 3) and f.rate is None


def test_value_broken_over_two_lines_is_found() -> None:
    assert fields_found(P("Synthetic Trading Co"), ["Synthetic", "Trading Co"]).found == 1
