from conftest import doc, para
from iris_eval.docmodel import parse_document
from iris_eval.gt import Cell, PageGT, Table
from iris_eval.repetition import MAX_PERIOD, MIN_EXTRA, find_repetition, longest_repeat
from iris_eval.score import score_page


def test_longest_repeat_counts_words_after_the_first_copy() -> None:
    assert longest_repeat([]) == longest_repeat(["a"]) == longest_repeat("a b c d".split()) == 0
    assert longest_repeat("x a a a y".split()) == 2
    assert longest_repeat("x a b a b a b y".split()) == 4
    assert longest_repeat("a b a c".split()) == 0  # the same word again, but not back to back
    phrase = [f"w{chr(97 + i % 26)}{i // 26 * 'x'}" for i in range(MAX_PERIOD)]
    assert longest_repeat(phrase * 3) == 2 * MAX_PERIOD


def test_a_loop_with_a_counter_is_a_repeat() -> None:
    assert longest_repeat([w for i in range(40) for w in ("item", str(i))]) == 78


def test_repeats_the_page_prints_are_not_held_against_the_reader() -> None:
    zeros = ["0"] * 60
    assert find_repetition(["Total", *zeros], zeros).flag is False
    r = find_repetition(zeros, ["0"] * 5)
    assert (r.repeated_words, r.gt_repeated_words, r.flag) == (59, 4, True)
    assert find_repetition(["a"] * MIN_EXTRA, []).flag is False  # one less than the limit
    assert find_repetition(["a"] * (MIN_EXTRA + 1), []).flag is True


def test_score_page_flags_loops_also_on_pages_with_tables_or_fields_only() -> None:
    loop = parse_document(doc(para(" ".join(["the same"] * 50))))
    table = PageGT("d/p", "d", "tables", "dev", "i.png", tables=[Table((Cell(0, 0, 1, 1, "0 " * 99),))])
    assert score_page(table, loop, 0.5)["repetition"]["flag"] is False
    table.tables = [Table((Cell(0, 0, 1, 1, "the same"),))]
    assert score_page(table, loop, 0.5)["repetition"]["flag"] is True
    assert score_page(PageGT("d/p", "d", "receipts", "dev", "i.png", pairs=[]), loop, 0.5)["repetition"]["flag"]
    assert score_page(table, None, 0.5)["repetition"]["flag"] is False
