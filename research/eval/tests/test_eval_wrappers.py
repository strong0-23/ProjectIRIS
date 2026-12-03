"""The eval/*.py wrappers run as the owner runs them: ``py eval\\private.py ...`` from a folder that
is not research/eval, with no PYTHONPATH and no OCR_PRIVATE_DATA. Synthetic photos only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "eval"
WRAPPERS = ("private", "prepare", "run_reader", "score", "fetch_pack", "export_dev")


def _env(tmp: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "OCR_PRIVATE_DATA", "OCR_PRIVATE_SEEN", "IRIS_EVAL_DATA")}
    env["IRIS_EVAL_DATA"] = str(tmp / "data")  # never the repository's eval/.data
    return env


def _run(tmp: Path, script: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(EVAL / f"{script}.py"), *args], cwd=cwd or tmp, env=_env(tmp),
                          capture_output=True, text=True, timeout=120)


def _photos(root: Path, n: int) -> None:
    root.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (16, 16), (i * 20, 255 - i * 20, 7)).save(root / f"IMG_{i:04d}.jpg")
    (root / "IMG_0000.jpg.gt.json").write_text(json.dumps({
        "text": None, "tables": None, "pairs": [{"key": "Total", "field": "total", "value": "1.00"}]}))


def test_the_module_path_is_not_set_outside_the_wrappers(tmp_path: Path) -> None:
    """The precondition the wrappers exist for: from another folder, without PYTHONPATH,
    ``py -m iris_eval.private`` fails (WO-005)."""
    r = subprocess.run([sys.executable, "-m", "iris_eval.private", "status"], cwd=tmp_path, env=_env(tmp_path),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "No module named 'iris_eval'" in r.stderr


@pytest.mark.parametrize("script", WRAPPERS)
def test_every_wrapper_starts_from_another_folder(tmp_path: Path, script: str) -> None:
    r = _run(tmp_path, script, "--help")
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout


def test_private_status_and_mark_seen_with_private_dir(tmp_path: Path) -> None:
    root = tmp_path / "IRIS private"  # a space in the name, as Windows folders often have
    _photos(root, 6)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    r = _run(tmp_path, "private", "status", "--private-dir", str(root))
    assert r.returncode == 0, r.stderr
    st = json.loads(r.stdout)
    receipts = st["categories"]["receipts"]
    assert receipts["dev"] + receipts["heldout"] == 6 and receipts["with_gt"] == 1 and st["flat_photos"] == 6
    assert "IMG_" not in r.stdout + r.stderr  # counts only, no file names
    r = _run(tmp_path, "private", "mark-seen", "--private-dir", str(root))
    assert r.returncode == 0, r.stderr
    assert (root / ".iris-seen.txt").is_file()
    st = json.loads(_run(tmp_path, "private", "status", "--private-dir", str(root)).stdout)
    assert st["categories"]["receipts"]["dev"] == 6 and st["categories"]["receipts"]["heldout"] == 0
    assert all((root / n).read_bytes() == b for n, b in before.items())  # originals untouched


def test_private_dir_relative_to_where_the_command_runs(tmp_path: Path) -> None:
    _photos(tmp_path / "work" / "photos", 2)
    r = _run(tmp_path, "private", "status", "--private-dir", "photos", "--private-category", "invoices",
             cwd=tmp_path / "work")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["categories"]["invoices"]["with_gt"] == 1


def test_private_without_a_folder_says_how_to_give_one(tmp_path: Path) -> None:
    for args in (("status",), ("mark-seen",), ("status", "--private-dir", str(tmp_path / "missing"))):
        r = _run(tmp_path, "private", *args)
        assert r.returncode == 2 and "--private-dir" in r.stderr, args
    assert not (tmp_path / "missing").exists()


def test_score_and_run_reader_take_private_dir(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    _photos(root, 1)
    out = tmp_path / "run"
    (out / "predictions").mkdir(parents=True)
    r = _run(tmp_path, "score", "--predictions", str(out / "predictions"), "--private-dir", str(root),
             "--out", str(out))
    assert r.returncode == 0, r.stderr
    results = json.loads((out / "results.json").read_text())
    assert results["run"]["datasets"] == ["private"] and len(results["pages"]) == 1
    for script, extra in (("score", ["--predictions", str(out)]), ("run_reader", ["--reader", "tesseract"])):
        r = _run(tmp_path, script, *extra, "--private", "--out", str(tmp_path / "o"))
        assert r.returncode == 1 and "--private-dir" in r.stderr, script
        r = _run(tmp_path, script, *extra, "--private-dir", str(tmp_path / "missing"), "--out", str(tmp_path / "o"))
        assert r.returncode == 1 and "does not exist" in r.stderr, script
