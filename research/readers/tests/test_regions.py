"""Tests of the shared region pipeline (readers/_common/regions.py): no model is loaded."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "_common"), str(ROOT.parent / "eval")]

import irisdoc  # noqa: E402
import regions  # noqa: E402

from iris_eval.docmodel import parse_document  # noqa: E402

PADDLE = {"text": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:"}


def box(label: str, x0: float, y0: float, x1: float, y1: float, score: float = 0.9) -> regions.Region:
    return regions.Region(label, score, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def page_text(blocks: list[dict[str, Any]]) -> list[str]:
    return [ln["text"] for b in blocks for ln in b.get("lines", [])]


def test_prompt_per_region() -> None:
    vl = regions.RegionReader(Path("."), PADDLE)
    assert vl.prompt_for("table") == "Table Recognition:"
    assert vl.prompt_for("display_formula") == vl.prompt_for("inline_formula") == "Formula Recognition:"
    assert {vl.prompt_for(v) for v in ("text", "formula_number", "doc_title", "number")} == {"OCR:"}


def test_reads_overlapping_regions_once() -> None:
    text, inside = box("text", 0, 0, 100, 100), box("text", 10, 10, 90, 60)
    assert regions.filter_overlaps([inside, text]) == [text]
    assert regions.filter_overlaps([box("reference", 0, 0, 100, 100), inside]) == [inside]
    assert regions.filter_overlaps([text, box("text", 200, 0, 204, 50)]) == [text]  # thinner than 6 pixels
    half = box("text", 0, 40, 100, 140)
    assert regions.filter_overlaps([text, half]) == [text, half]
    # Text inside a picture stays, text inside a table does not; a formula inside text is read with it.
    picture, table = box("image", 0, 0, 100, 100), box("table", 0, 0, 100, 100)
    assert regions.filter_overlaps([picture, inside]) == [picture, inside]
    assert regions.filter_overlaps([table, inside]) == [table]
    assert regions.filter_overlaps([table, picture]) == [table, picture]
    assert regions.filter_overlaps([box("inline_formula", 10, 10, 30, 20), text]) == [text]

    # Found twice: the surer one stays, in its place in the reading order.
    again, after = box("text", 0, 0, 100, 98, 0.5), box("text", 0, 200, 100, 300)
    assert regions.select_regions([again, text, after], 1000, 1000) == [text, after]
    # Inside a heading or formula: part of it. A picture over the whole page does not count, unless alone.
    title, page = box("doc_title", 0, 0, 100, 100), box("image", 0, 0, 1000, 990)
    assert regions.select_regions([inside, title], 1000, 1000) == [title]
    assert regions.select_regions([page, text], 1000, 1000) == [text]
    assert regions.select_regions([page], 1000, 1000) == [page]


def test_outlines_of_tilted_regions() -> None:
    square = regions.Region("text", 0.9, [[0, 0], [10, 0], [10, 10], [0, 10]])
    diamond = regions.Region("text", 0.9, [[5, 0], [10, 5], [5, 10], [0, 5]])
    assert regions.shared_area(square, diamond) == regions.shared_area(diamond, square) == pytest.approx(50)
    backwards = regions.Region("text", 0.9, list(reversed(diamond.quad)))
    assert regions.shared_area(square, backwards) == pytest.approx(50)
    assert regions.shared_area(square, regions.Region("text", 0.9, [[20, 0], [30, 0], [30, 9], [20, 9]])) == 0
    # Two tilted lines whose upright rectangles overlap almost completely are both read.
    first = regions.Region("text", 0.9, [[0, 0], [100, 50], [100, 60], [0, 10]])
    second = regions.Region("text", 0.9, [[0, 15], [100, 65], [100, 75], [0, 25]])
    assert regions.select_regions([first, second], 1000, 1000) == [first, second]

    image = pytest.importorskip("PIL.Image")
    crop = regions.cut_out(image.new("RGB", (20, 20), "black"), diamond)
    assert crop.size == (10, 10)
    assert crop.getpixel((5, 5)) == (0, 0, 0) and crop.getpixel((0, 0)) == (255, 255, 255)


def test_repetition_cut() -> None:
    cut = regions.cut_repetition

    def kept(text: str, min_count: int = 50) -> str:
        a, b = cut(text, min_count)
        return text[a:b]

    phrase = "the same phrase, "
    assert kept("Total 12.50: " + phrase * 20) == "Total 12.50:"  # the space belongs to the phrase
    assert kept("ab" * 40) == "ab"
    assert kept("\n".join(["same line"] * 12)) == "same line"
    assert kept("ab" * 40, min_count=5000) == "ab" * 40  # the rule starts at a length
    for text in ("", "   ", "short", "A normal sentence, long enough to be looked at, with no repeats at all. " * 2,
                 "\n".join(f"item {i}" for i in range(40))):
        assert kept(text) == text


def test_region_blocks() -> None:
    text = "<fcel>Item<fcel>Price<nl><fcel>Tea<fcel>2.50<nl>"
    conf = [0.9] * len(text)
    conf[text.index("2.50") + 1] = 0.2
    (table,) = regions.region_blocks("table", [5, 5, 90, 50], text, conf, 100, 100)
    assert table["type"] == "table" and table["box"] == [5, 5, 90, 50]
    cells = {(c["row"], c["col"]): (c["text"], c["confidence"]) for c in table["table"]["cells"]}
    assert cells == {(0, 0): ("Item", 0.9), (0, 1): ("Price", 0.9), (1, 0): ("Tea", 0.9), (1, 1): ("2.50", 0.2)}

    (title,) = regions.region_blocks("doc_title", [0, 0, 50, 10], "Invoice 7", [0.8] * 9, 100, 100)
    assert title["type"] == "heading" and page_text([title]) == ["Invoice 7"]
    assert regions.region_blocks("footer", [0, 0, 50, 10], "Page 1", [0.8] * 6, 100, 100)[0]["type"] == "other"
    assert regions.region_blocks("text", [0, 0, 50, 10], "", [], 100, 100) == []
    # The confidences are cut with the text.
    loop = "Sum 3 " + "again and " * 20
    low = [0.9] * 6 + [0.1] * (len(loop) - 6)
    (para,) = regions.region_blocks("text", [0, 0, 50, 10], loop, low, 100, 100)
    assert page_text([para]) == ["Sum 3"]
    assert [w["confidence"] for w in para["lines"][0]["words"]] == [0.9, 0.9]


# --------------------------------------------------------------------------- text outside the regions


def test_a_line_is_covered_only_by_regions_that_hold_nearly_all_of_it() -> None:
    line = box("text", 100, 100, 400, 130)  # 300 long, 30 high
    assert regions.covered(line, [box("text", 90, 90, 410, 300)])
    assert regions.covered(line, [box("text", 105, 108, 395, 122)])  # a detected line is grown on every side
    assert regions.covered(line, [box("text", 90, 90, 250, 140), box("table", 250, 90, 410, 140)])  # together
    assert regions.covered(line, [box("text", 90, 90, 375, 140)])  # 25 outside: less than its height
    assert not regions.covered(line, [box("text", 90, 90, 350, 140)])  # 50 outside: an amount could stand there
    assert not regions.covered(line, [])
    assert not regions.covered(line, [box("text", 90, 131, 410, 300)])  # the region starts below it
    digit = box("text", 100, 100, 120, 130)  # higher than long: judged along its height
    assert not regions.covered(digit, [box("text", 100, 120, 400, 300)])
    assert regions.covered(digit, [box("text", 100, 110, 400, 300)])
    column = box("text", 100, 100, 130, 400)
    assert regions.covered(column, [box("text", 110, 90, 120, 390)])
    backwards = regions.Region("text", 0.9, [[90, 140], [410, 140], [410, 90], [90, 90]])
    assert regions.covered(line, [backwards])


def test_outside_lines_take_their_place_in_the_reading_order() -> None:
    def block(name: str) -> list[dict[str, Any]]:
        return [irisdoc.make_block("paragraph", [irisdoc.make_line(name)])]

    found = [box("text", 0, 100, 400, 200), box("image", 0, 250, 400, 500), box("text", 0, 600, 400, 700)]
    parts = [block("one"), [], block("two")]
    outside = [(box("text", 0, 10, 400, 30), block("top")), (box("text", 50, 300, 200, 320), block("in picture 1")),
               (box("text", 50, 400, 200, 420), block("in picture 2")), (box("text", 0, 900, 400, 920), block("end"))]
    assert page_text(regions.place(found, parts, outside)) == [
        "top", "one", "in picture 1", "in picture 2", "two", "end"]
    assert page_text(regions.place([], [], outside[:2])) == ["top", "in picture 1"]
    assert parts[0] == block("one")  # the answers themselves stay as they are


class FakePipeline(regions.RegionReader):
    """The real ``read`` with the three models replaced by fixed answers."""

    def __init__(self, found: list[regions.Region], lines: list[regions.Region], fast: str = "") -> None:
        super().__init__(Path("."), PADDLE)
        self.found, self.lines, self.fast = found, lines, fast

    def regions(self, img: Any) -> list[regions.Region]:
        return self.found

    def text_lines(self, bgr: Any) -> list[regions.Region]:
        return self.lines

    def fast_reading(self, bgr: Any, line: regions.Region) -> dict[str, Any] | None:
        return irisdoc.make_line(self.fast, line.box, 0.9) if self.fast else None


def test_no_found_line_disappears() -> None:
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    img = image.new("RGB", (500, 500), "white")
    text, picture, empty = box("text", 0, 0, 500, 100), box("image", 0, 100, 500, 300), box("text", 0, 300, 500, 400)
    lines = [box("text", 10, 10, 400, 30), box("text", 10, 150, 400, 170), box("text", 10, 320, 400, 340),
             box("text", 10, 450, 400, 470)]
    asked: list[tuple[tuple[int, int], str]] = []

    def ask(part: Any, prompt: str) -> tuple[str, list[float]]:
        asked.append((part.size, prompt))
        answer = {100: "region", 20: f"line {len(asked)}"}[part.height] if len(asked) in (1, 3, 5) else ""
        return answer, [0.8] * len(answer)

    p = FakePipeline([text, picture, empty], lines, fast="seen by PP-OCRv6")
    blocks = p.read(img, ask)
    # The picture is not sent as a region; its line, the line of the region without an answer, and the line
    # outside every region are.
    assert asked == [((500, 100), "OCR:"), ((500, 100), "OCR:")] + [((390, 20), "OCR:")] * 3
    assert page_text(blocks) == ["region", "line 3", "seen by PP-OCRv6", "line 5"]
    assert [b["flags"] for b in blocks] == [[], [], ["outside-regions"], []]
    assert p.counts == {"linesFound": 4, "linesOutside": 3, "linesFlagged": 1}
    words = {w.text: w.flagged for ln in parse_document(irisdoc.document(500, 500, blocks)).lines for w in ln.words}
    assert words["seen"] and not words["region"] and not words["line"]

    # Neither model reads it: its place is still reported. And a page without regions is not an empty page.
    (only,) = FakePipeline([], lines[:1]).read(img, lambda part, prompt: ("", []))
    assert only["flags"] == ["outside-regions"] and only["box"] == [10, 10, 400, 30] and "lines" not in only
    assert parse_document(irisdoc.document(500, 500, [only])).lines == []


def test_glm_ocr_has_two_modes() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("glm_ocr_reader", ROOT / "glm_ocr" / "reader.py")
    assert spec and spec.loader
    glm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glm)
    whole, parts = glm.Reader(Path("."), "cpu"), glm.Reader(Path("."), "cpu", "regions")
    assert whole.info().name == "glm-ocr" and whole.info().settings["mode"] == "whole page, no layout model"
    assert "outsideRegions" not in whole.extra() and "repetition_penalty" not in whole.info().settings
    assert parts.info().name == "glm-ocr-regions" and parts.info().settings["repetition_penalty"] == 1.1
    assert parts.pipeline.prompt_for("table") == "Table Recognition:"
    assert parts.pipeline.prompt_for("header") == "Text Recognition:"
    with pytest.raises(SystemExit):
        glm.Reader(Path("."), "cpu", "other")


def test_glm_tables_come_back_as_html() -> None:
    html = "<table><tr><td>Tea</td><td>2.50</td></tr></table>"
    (table,) = regions.region_blocks("table", [0, 0, 50, 20], html, [0.9] * len(html), 100, 100)
    assert [c["text"] for c in table["table"]["cells"]] == ["Tea", "2.50"] and table["box"] == [0, 0, 50, 20]
