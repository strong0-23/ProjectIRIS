"""Converters to iris-gt/1, on synthetic native records shaped like each dataset's documented format."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iris_eval.datasets.cord_v2 import cord_lines, cord_pairs
from iris_eval.datasets.doclaynet import DocLayNet, doclaynet_lines, letter_spaced
from iris_eval.datasets.fatura import fatura_gt
from iris_eval.datasets.funsd import funsd_gt
from iris_eval.datasets.omnidocbench import omnidoc_gt, transcribed
from iris_eval.datasets.tabrecset import parse_label, tabrecset_tables
from iris_eval.gt import parse_gt


def _valid(**parts: object) -> None:
    parse_gt({"schema": "iris-gt/1", "id": "d/p", "dataset": "d", "category": "receipts", "split": "dev",
              "image": "x.png", **parts})


def test_cord_rows_and_fields() -> None:
    gt = {
        "valid_line": [
            {"words": [{"text": "2", "row_id": 7, "quad": {"x1": 50, "y1": 10, "y3": 14}},
                       {"text": "NASI", "row_id": 7, "quad": {"x1": 0, "y1": 10, "y3": 14}}]},
            {"words": [{"text": "TOTAL", "row_id": 9, "quad": {"x1": 0, "y1": 40, "y3": 44}},
                       {"text": "", "row_id": 9, "quad": {"x1": 9, "y1": 40, "y3": 44}}]},
            {"words": [{"text": "SHOP", "quad": {"x1": 0, "y1": 1, "y3": 3}}]},
        ],
        "gt_parse": {"menu": {"nm": "NASI", "cnt": "2", "price": ["20,000", "1"]},
                     "sub_total": {"subtotal_price": "20,000", "tax_price": "2,000"},
                     "total": {"total_price": "22,000", "cashprice": "50,000", "changeprice": "28,000"}},
    }
    assert cord_lines(gt) == ["SHOP", "NASI 2", "TOTAL"]
    pairs = cord_pairs(gt)
    assert {"key": "NASI", "field": "item_amount", "value": "20,000"} in pairs
    assert {"key": "NASI", "field": "item_amount", "value": "1"} in pairs
    assert {"key": None, "field": "item_name", "value": "NASI"} in pairs
    assert {"key": None, "field": "tax", "value": "2,000"} in pairs
    assert {"key": None, "field": "change", "value": "28,000"} in pairs
    _valid(text={"lines": cord_lines(gt)}, pairs=pairs)
    assert cord_pairs({}) == [] and cord_lines({}) == []


def test_doclaynet_keeps_columns_together_and_empty_page_is_not_annotated() -> None:
    cells = {"cells": [{"bbox": [0, 5, 1, 1], "text": "  title  "}, {"bbox": [0, 0, 1, 1], "text": " "},
                       {"bbox": [10, 100, 10, 10], "text": "left 1"}, {"bbox": [10, 120, 10, 10], "text": "left 2"},
                       {"bbox": [300, 100, 10, 10], "text": "right 1"}]}
    assert doclaynet_lines(cells) == ["title", "left 1", "left 2", "right 1"]
    assert doclaynet_lines({"cells": []}) is None
    assert doclaynet_lines({}) is None


def test_doclaynet_letter_spaced_text_layer_is_not_annotated() -> None:
    broken = ["we re c e n t l y i n t roduced", "a new one"]
    assert letter_spaced(broken)
    assert doclaynet_lines({"cells": [{"bbox": [0, i, 1, 1], "text": t} for i, t in enumerate(broken)]}) is None
    assert not letter_spaced(["Plan B is a go", "x y", "1 2 of 3"]) and not letter_spaced([])


def test_doclaynet_formula_boxes_are_left_out_and_mark_the_page(tmp_path: Path) -> None:
    files = {"p1": {"image": "core/PNG/p1.png", "cells": "extra/JSON/p1.json"},
             "p2": {"image": "core/PNG/p2.png", "cells": "extra/JSON/p2.json"}}
    coco = {"categories": [{"id": 3, "name": "Formula"}, {"id": 10, "name": "Text"}],
            "images": [{"id": 1, "file_name": "p1.png"}, {"id": 2, "file_name": "p2.png"}],
            "annotations": [{"image_id": 1, "category_id": 3, "bbox": [0, 50, 100, 20]},
                            {"image_id": 2, "category_id": 10, "bbox": [0, 50, 100, 20]}]}
    cells = {"cells": [{"bbox": [10, 10, 50, 8], "text": "where"}, {"bbox": [10, 55, 8, 8], "text": "x"}]}
    (tmp_path / "pack.json").write_text(json.dumps({"population": [{"id": "p1"}, {"id": "p2"}], "files": files}))
    (tmp_path / "extra/JSON").mkdir(parents=True)
    for p in files:
        (tmp_path / f"extra/JSON/{p}.json").write_text(json.dumps(cells))
    with pytest.raises(FileNotFoundError, match="layout boxes"):
        DocLayNet().convert(tmp_path, "p1")
    (tmp_path / "core/COCO").mkdir(parents=True)
    (tmp_path / "core/COCO/test.json").write_text(json.dumps(coco))
    c = DocLayNet()
    assert c.convert(tmp_path, "p1")["text"] == {"lines": ["where"], "reading_order": False, "complete": False}
    assert c.convert(tmp_path, "p2")["text"] == {"lines": ["where", "x"], "reading_order": False}


def test_fatura_other_holds_the_page_and_regions_add_only_what_it_lacks() -> None:
    ann = {"TOTAL": {"text": "TOTAL : 12.50 $"}, "SELLER_NAME": {"text": "Synthetic Co"},
           "OTHER": {"text": "INVOICE\nTOTAL: 12.50 $\nthank you"}}
    lines, pairs = fatura_gt(ann)
    assert lines == ["INVOICE", "TOTAL: 12.50 $", "thank you", "Synthetic Co"]
    assert [(p["field"], p["value"]) for p in pairs] == [("total", "12.50 $"), ("seller_name", "Synthetic Co")]


def test_fatura_regions_fields_and_labels() -> None:
    ann = {"TITLE": {"bbox": [1], "text": "INVOICE"},
           "DATE": {"bbox": [1], "text": "Date: 20-Mar-2008"},
           "TOTAL": {"bbox": [1], "text": "TOTAL 123.00 EUR"},
           "SELLER NAME": {"bbox": [1], "text": "Synthetic Co"},
           "TABLE": [{"bbox": [1], "text": "Item Qty\nWidget 2"}],
           "LOGO": {"bbox": [1]}}
    lines, pairs = fatura_gt(ann)
    assert lines == ["INVOICE", "Date: 20-Mar-2008", "TOTAL 123.00 EUR", "Synthetic Co", "Item Qty", "Widget 2"]
    assert {"key": "Date", "field": "date", "value": "20-Mar-2008"} in pairs
    assert {"key": None, "field": "total", "value": "TOTAL 123.00 EUR"} in pairs
    assert {"key": None, "field": "seller_name", "value": "Synthetic Co"} in pairs
    assert len(pairs) == 3
    _valid(text={"lines": lines}, pairs=pairs)


def test_tabrecset_labels_tables_and_reindexing() -> None:
    assert parse_label("3-2-1-1-a-b - c") == (3, 2, 1, 1, "a-b - c")
    assert parse_label("2-1-1-1") == (2, 1, 1, 1, "")
    assert parse_label("table") is None and parse_label("x-1-1-1-y") is None
    ann = {"shapes": [{"label": "1-1-1-2-Head", "group_id": 0}, {"label": "2-1-1-1-a", "group_id": 0},
                      {"label": "2-2-1-1-b", "group_id": 0}, {"label": "1-1-1-1-solo", "group_id": 1},
                      {"label": "table", "group_id": 0}]}
    tables = tabrecset_tables(ann)
    assert len(tables) == 2
    assert tables[0]["cells"][0] == {"row": 0, "col": 0, "rowSpan": 1, "colSpan": 2, "text": "Head"}
    assert [c["text"] for c in tables[0]["cells"]] == ["Head", "a", "b"]
    _valid(tables=tables)


def test_funsd_links_question_to_answer_either_direction() -> None:
    ann = {"form": [
        {"id": 0, "text": "Date:", "label": "question", "box": [0, 10, 5, 12], "linking": [[0, 1]]},
        {"id": 1, "text": "1/2/99", "label": "answer", "box": [6, 10, 9, 12], "linking": [[0, 1]]},
        {"id": 2, "text": "To", "label": "question", "box": [0, 20, 5, 22], "linking": [[3, 2]]},
        {"id": 3, "text": "Someone", "label": "answer", "box": [6, 20, 9, 22], "linking": [[3, 2]]},
        {"id": 4, "text": "FORM", "label": "header", "box": [0, 0, 9, 2], "linking": [[4, 0]]},
        {"id": 5, "text": "", "label": "answer", "box": [0, 30, 1, 31], "linking": [[2, 5]]},
    ]}
    lines, pairs = funsd_gt(ann)
    assert lines == ["FORM", "Date:", "1/2/99", "To", "Someone"]
    assert pairs == [{"key": "Date:", "field": None, "value": "1/2/99"},
                     {"key": "To", "field": None, "value": "Someone"}]
    _valid(text={"lines": lines}, pairs=pairs)


def test_omnidocbench_order_ignore_and_tables() -> None:
    item = {"layout_dets": [
        {"category_type": "text_block", "order": 2, "text": "second para\nline 2"},
        {"category_type": "title", "order": 0, "text": "Title"},
        {"category_type": "table", "order": 1,
         "html": "<table><tr><td>h1</td><td>h2</td></tr><tr><td>1</td><td>2</td></tr></table>"},
        {"category_type": "figure", "order": 3},
        {"category_type": "header", "order": 4, "text": "ignored header", "ignore": True},
        {"category_type": "equation_isolated", "order": 5, "latex": "x^2"},
    ]}
    lines, ordered, tables = omnidoc_gt(item)
    assert lines == ["Title", "h1", "h2", "1", "2", "second para", "line 2"]
    assert ordered is True and len(tables) == 1 and len(tables[0]["cells"]) == 4
    lines2, ordered2, _ = omnidoc_gt({"layout_dets": [{"category_type": "text_block", "text": "x"}]})
    assert lines2 == ["x"] and ordered2 is False
    _valid(text={"lines": lines, "reading_order": ordered}, tables=tables)


def test_omnidocbench_untranscribed_text_marks_the_page() -> None:
    text = {"category_type": "text_block", "order": 0, "text": "x"}
    table = {"category_type": "table", "order": 1, "html": "<table><tr><td>1</td></tr></table>"}
    assert transcribed({"layout_dets": [text, table, {"category_type": "figure"}, {"category_type": "abandon"}]})
    for d in ({"category_type": "equation_isolated", "latex": "x^2"}, {"category_type": "text_mask"},
              {"category_type": "table"}, {"category_type": "text_block", "text": " "}, {**text, "ignore": True}):
        assert not transcribed({"layout_dets": [text, d]})
