"""``--page-list`` on score and run_reader (WO-002): only the listed pages are read and scored."""

import json
from pathlib import Path

import pytest
from PIL import Image

from conftest import doc, para, word
from iris_eval import run_reader, score
from iris_eval.private import load_private


def _photos(root: Path, seen: Path) -> None:
    d = root / "receipts"
    d.mkdir(parents=True)
    for name in ("r1", "r2"):
        Image.new("RGB", (20, 20), "white").save(d / f"{name}.png")
        (d / f"{name}.gt.json").write_text(json.dumps({"text": {"lines": ["Total 12.50"], "reading_order": True},
                                                       "pairs": None, "tables": None}))
    seen.write_text("receipts/r1.png\nreceipts/r2.png\n")


def test_score_page_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, seen = tmp_path / "private", tmp_path / "seen.txt"
    _photos(root, seen)
    monkeypatch.setenv("OCR_PRIVATE_DATA", str(root))
    monkeypatch.setenv("OCR_PRIVATE_SEEN", str(seen))
    entries = load_private("dev")
    assert len(entries) == 2
    keep = entries[1]
    preds = tmp_path / "preds" / "private"
    preds.mkdir(parents=True)
    (preds / f"{keep.key}.json").write_text(json.dumps(doc(para([word("Total"), word("12.50")]))))
    plist = tmp_path / "pages.jsonl"
    plist.write_text(json.dumps({"dataset": keep.dataset, "key": keep.key, "image": "x"}) + "\n")
    out = tmp_path / "out"
    assert score.main(["--predictions", str(tmp_path / "preds"), "--private", "--split", "dev",
                       "--page-list", str(plist), "--out", str(out)]) == 0
    r = json.loads((out / "results.json").read_text())
    assert [p["id"] for p in r["pages"]] == [keep.id]
    assert r["aggregates"]["dev|ALL"]["missing_predictions"] == 0
    assert r["run"]["page_list"] == {"file": "pages.jsonl", "pages": 1}
    # Without the list the unread page counts as missing (scored as empty output).
    out2 = tmp_path / "out2"
    assert score.main(["--predictions", str(tmp_path / "preds"), "--private", "--split", "dev",
                       "--out", str(out2)]) == 0
    assert json.loads((out2 / "results.json").read_text())["aggregates"]["dev|ALL"]["missing_predictions"] == 1


def test_run_reader_page_list_empty_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, seen = tmp_path / "private", tmp_path / "seen.txt"
    _photos(root, seen)
    monkeypatch.setenv("OCR_PRIVATE_DATA", str(root))
    monkeypatch.setenv("OCR_PRIVATE_SEEN", str(seen))
    plist = tmp_path / "pages.jsonl"
    plist.write_text(json.dumps({"dataset": "other", "key": "nothing"}) + "\n")
    assert run_reader.main(["--reader", "tesseract", "--private", "--page-list", str(plist),
                            "--out", str(tmp_path / "o")]) == 1
