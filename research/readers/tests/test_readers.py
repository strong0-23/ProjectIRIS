"""Tests for the WO-002 reader helpers and output mappers (synthetic input only; no models)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_common"))

import irisdoc  # noqa: E402
import vlm  # noqa: E402

sys.path.insert(0, str(ROOT.parents[1] / "research" / "eval"))
from iris_eval.docmodel import parse_document  # noqa: E402


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"reader_{name}", ROOT / name / "reader.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def page_text(blocks: list[dict[str, Any]]) -> list[str]:
    doc = irisdoc.document(100, 100, blocks)
    return [ln.text for ln in parse_document(doc).lines]


# ----------------------------------------------------------------- tables and markup


def test_html_table_spans_and_grid() -> None:
    html = ("<table><tr><td rowspan=2>A</td><td colspan=2>B<br>C</td></tr>"
            "<tr><td>D</td><td>E</td></tr><tr><td><table><tr><td>x</td></tr></table>F</td></tr></table>")
    (cells,) = irisdoc.html_tables(html)
    by_pos = {(c["row"], c["col"]): c for c in cells}
    assert by_pos[(0, 0)]["rowSpan"] == 2 and by_pos[(0, 1)]["colSpan"] == 2
    assert by_pos[(0, 1)]["text"] == "B C"
    assert by_pos[(1, 1)]["text"] == "D" and by_pos[(1, 2)]["text"] == "E"
    assert by_pos[(2, 0)]["text"] == "F"  # nested table text is not merged into the outer cell


def test_markup_blocks_text_tables_and_confidence() -> None:
    s = "# Title\n\nSome **bold** text\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<table><tr><td>z</td></tr></table>\nend"
    conf = [0.9] * len(s)
    k = s.index("bold")
    for i in range(k, k + 4):
        conf[i] = 0.2
    blocks = irisdoc.markup_blocks(s, conf)
    kinds = [b["type"] for b in blocks]
    assert kinds == ["paragraph", "table", "table", "paragraph"]
    words = blocks[0]["lines"][1]["words"]
    assert [w["text"] for w in words] == ["Some", "bold", "text"]
    assert words[1]["confidence"] == 0.2 and words[0]["confidence"] == 0.9
    assert blocks[0]["lines"][0]["text"] == "Title"
    assert [c["text"] for c in blocks[1]["table"]["cells"]] == ["a", "b", "1", "2"]
    assert blocks[2]["table"]["cells"][0]["text"] == "z"
    assert page_text(blocks)[-1] == "end"


def test_markup_without_confidence_is_none() -> None:
    blocks = irisdoc.markup_blocks("hello world")
    assert blocks[0]["lines"][0]["words"][0]["confidence"] is None


# ----------------------------------------------------------------- DocTags


DOCTAGS = ("<doctag><title><loc_10><loc_20><loc_490><loc_40>Annual Report</title>"
           "<text><loc_10><loc_50><loc_490><loc_90>First line\nsecond line</text>"
           "<unordered_list><list_item><loc_10><loc_100><loc_200><loc_110>- item one</list_item></unordered_list>"
           "<otsl><loc_10><loc_200><loc_490><loc_300><ched>Name<lcel><ched>Qty<nl>"
           "<fcel>Apple<fcel>3<ecel><nl><fcel>Pear<ucel><fcel>4<nl></otsl>"
           "<page_footer><loc_0><loc_490><loc_50><loc_500>7</page_footer></doctag>")


def test_doctags_leaves_boxes_and_tables() -> None:
    els = irisdoc.parse_doctags(DOCTAGS)
    assert [e.kind for e in els] == ["heading", "paragraph", "list", "table", "other"]
    assert els[0].text == "Annual Report" and els[0].box == [10, 20, 490, 40]
    assert els[1].text == "First line\nsecond line"
    t = {(c["row"], c["col"]): c for c in els[3].cells}
    assert t[(0, 0)]["text"] == "Name" and t[(0, 0)]["colSpan"] == 2
    assert t[(0, 2)]["text"] == "Qty"
    assert t[(1, 0)]["text"] == "Apple" and t[(1, 0)]["rowSpan"] == 1
    assert t[(2, 0)]["text"] == "Pear" and t[(2, 0)]["rowSpan"] == 1
    assert t[(1, 1)]["text"] == "3" and t[(1, 1)]["rowSpan"] == 2  # ucel below it


def test_doctags_blocks_scale_and_confidence() -> None:
    conf = [1.0] * len(DOCTAGS)
    k = DOCTAGS.index("Annual")
    conf[k + 2] = 0.1
    blocks = irisdoc.doctags_blocks(DOCTAGS, 1000, 2000, conf)
    assert blocks[0]["box"] == [20.0, 80.0, 980.0, 160.0]
    w = blocks[0]["lines"][0]["words"]
    assert w[0]["text"] == "Annual" and w[0]["confidence"] == 0.1 and w[1]["confidence"] == 1.0
    assert [ln["text"] for ln in blocks[1]["lines"]] == ["First line", "second line"]
    table = blocks[3]["table"]
    assert table["rows"] == 3 and table["cols"] == 3


def test_doctags_unclosed_leaf_at_end() -> None:
    els = irisdoc.parse_doctags("<doctag><text><loc_1><loc_2><loc_3><loc_4>cut off here")
    assert len(els) == 1 and els[0].text == "cut off here"


# ----------------------------------------------------------------- Florence-2


def test_florence_regions_to_lines() -> None:
    fl = load("florence2")
    raw = "</s><s>TOTAL<loc_100><loc_200><loc_300><loc_200><loc_300><loc_250><loc_100><loc_250>12.50<loc_400>" \
          "<loc_200><loc_500><loc_200><loc_500><loc_250><loc_400><loc_250></s>"
    regs = irisdoc.florence_regions(raw)
    assert [r[0] for r in regs] == ["TOTAL", "12.50"]
    conf = [0.95] * len(raw)
    blocks = fl.regions_to_blocks(raw, conf, 1000, 1000)
    texts = [b["lines"][0]["text"] for b in blocks]
    assert "12.50" in texts
    b = blocks[texts.index("12.50")]
    assert b["box"] == pytest.approx([400.5, 200.5, 500.5, 250.5])


# ----------------------------------------------------------------- token confidences


class FakeTok:
    """Byte-level style: token 9 and 10 are the two halves of one multi-byte character; tokens
    that start a word carry a leading space that a lone decode would keep."""

    vocab = {1: "He", 2: "llo", 3: " world", 9: b"\xe2\x82", 10: b"\xac", 4: " 5"}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        data = b""
        for i in ids:
            v = self.vocab[i]
            data += v if isinstance(v, bytes) else v.encode()
        return data.decode("utf-8", errors="replace")


def test_decode_with_probs_handles_split_characters() -> None:
    text, conf = vlm.decode_with_probs(FakeTok(), [1, 2, 3, 4, 9, 10], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert text == "Hello world 5€"
    assert len(conf) == len(text)
    assert conf[0] == 0.9 and conf[2] == 0.8 and conf[-1] == 0.4  # the euro sign takes min(0.5, 0.4)
    words = irisdoc.words_with_confidence(text, conf)
    assert [(w["text"], w["confidence"]) for w in words] == [("Hello", 0.8), ("world", 0.7), ("5€", 0.4)]


# ----------------------------------------------------------------- pipeline mappers


def test_ppstructure_mapping_assigns_lines_and_tables() -> None:
    ps = load("ppstructurev3")
    j = {
        "parsing_res_list": [
            {"block_label": "table", "block_bbox": [0, 100, 100, 200], "block_order": 2, "block_content": "<table>"},
            {"block_label": "doc_title", "block_bbox": [0, 0, 100, 20], "block_order": 1, "block_content": "T"},
        ],
        "overall_ocr_res": {"rec_texts": ["Title", "Item", "3", "stray"], "rec_scores": [0.99, 0.9, 0.4, 0.8],
                            "rec_boxes": [[0, 0, 50, 10], [0, 110, 40, 120], [60, 110, 70, 120], [0, 300, 10, 310]]},
        "table_res_list": [{"pred_html": "<table><tr><td>Item</td><td>3</td></tr></table>",
                            "table_ocr_pred": {"rec_texts": ["Item", "3"], "rec_scores": [0.9, 0.4]}}],
    }
    blocks = ps.structure_to_blocks(j, 100, 400)
    assert [b["type"] for b in blocks] == ["heading", "table", "paragraph"]
    cells = blocks[1]["table"]["cells"]
    assert [(c["text"], c["confidence"]) for c in cells] == [("Item", 0.9), ("3", 0.4)]
    assert "lines" not in blocks[1]
    assert page_text(blocks) == ["Title", "Item", "3", "stray"]


def test_doctr_export_mapping() -> None:
    dt = load("doctr")
    page = {"blocks": [{"geometry": [[0, 0], [1, 0.1]], "lines": [{"geometry": [[0, 0], [1, 0.1]], "words": [
        {"value": "Hello", "confidence": 0.9, "geometry": [[0, 0], [0.5, 0.1]]},
        {"value": "there", "confidence": 0.3, "geometry": [[0.5, 0], [1, 0.1]]}]}]}],
        "tables": [{"geometry": [[0, 0.5], [1, 1]], "cells": [
            {"value": "A", "confidence": 0.8, "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 0,
             "geometry": [[0, 0.5], [0.5, 1]]}]}]}
    blocks = dt.export_to_blocks(page, 200, 100)
    assert blocks[0]["lines"][0]["text"] == "Hello there" and blocks[0]["lines"][0]["confidence"] == 0.3
    assert blocks[0]["lines"][0]["words"][1]["box"] == [100.0, 0.0, 200.0, 10.0]
    assert blocks[1]["table"]["cells"][0]["rowSpan"] == 2


def test_paddleocr_vl_pipeline_mapping() -> None:
    pv = load("paddleocr_vl")
    j = {"parsing_res_list": [
        {"block_label": "text", "block_content": "line a\nline b", "block_bbox": [0, 0, 10, 10], "block_order": 1},
        {"block_label": "table", "block_content": "<table><tr><td>x</td></tr></table>", "block_bbox": [0, 20, 10, 30],
         "block_order": 2},
        {"block_label": "image", "block_content": "", "block_bbox": [0, 40, 10, 50], "block_order": 3}]}
    blocks = pv.vl_blocks(j, 10, 60)
    assert [b["type"] for b in blocks] == ["paragraph", "table"]
    assert blocks[1]["box"] == [0.0, 20.0, 10.0, 30.0]


# ----------------------------------------------------------------- page loop and documents


def test_run_pages_resume_and_failures(tmp_path: Path) -> None:
    pages = tmp_path / "pages.jsonl"
    pages.write_text("\n".join(json.dumps({"dataset": "d", "key": k, "image": str(tmp_path / k)})
                               for k in ("a", "b", "c")) + "\n", encoding="utf-8")
    calls: list[str] = []

    def read(image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        calls.append(image.name)
        if image.name == "b":
            raise ValueError("boom /some/private/path")
        return 10, 10, [irisdoc.make_block("paragraph", [irisdoc.make_line("x", None, 0.9)])]

    def info() -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("fake", "1", [], 0.5)

    ap = irisdoc.common_args("t")
    args = ap.parse_args(["--pages", str(pages), "--out", str(tmp_path / "out")])
    assert irisdoc.run_pages(info, lambda: None, read, args) == 3
    assert (tmp_path / "out" / "d" / "a.json").is_file() and not (tmp_path / "out" / "d" / "b.json").exists()
    fail = (tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8")
    assert "private" not in fail and '"error": "ValueError"' in fail
    doc = json.loads((tmp_path / "out" / "d" / "a.json").read_text(encoding="utf-8"))
    assert doc["source"]["confidenceThreshold"] == 0.5 and doc["source"]["timings"]["totalSeconds"] >= 0
    assert parse_document(doc).declared_threshold == 0.5
    calls.clear()
    irisdoc.run_pages(info, lambda: None, read, args)
    assert calls == ["b"]  # resume: only the failed page is tried again
    lines = (tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # one record per page that is still missing
    meta = (tmp_path / "out" / "reader.json").read_text(encoding="utf-8")
    (tmp_path / "out" / "d" / "b.json").write_text("{}", encoding="utf-8")
    assert irisdoc.run_pages(info, lambda: None, read, args) == 0  # nothing left to read
    assert (tmp_path / "out" / "reader.json").read_text(encoding="utf-8") == meta


def test_peak_rss_is_reported() -> None:
    v = irisdoc.peak_rss_bytes()
    assert v is None or v > 1_000_000
