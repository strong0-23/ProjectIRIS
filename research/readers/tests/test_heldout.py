"""The held-out reporting run: refuses without its flag and gives out totals only (synthetic data)."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("heldout", ROOT / "research" / "bakeoff" / "heldout.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    (folder / "index").mkdir(parents=True)
    rows = [{"id": f"set/{s}{i}", "key": f"{s}{i}", "dataset": "set", "category": "receipts", "split": s,
             "gt": f"gt/{s}{i}.json", "image": f"img/{s}{i}.png"} for s in ("dev", "heldout") for i in range(2)]
    (folder / "index" / "set.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_refuses_without_the_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    h = load()
    assert h.main(["--only", "doctr", "--work", str(tmp_path / "w"), "--data-dir", str(data(tmp_path))]) == 2
    assert "refusing" in capsys.readouterr().err
    assert h.main([h.FLAG, "--only", "nothing", "--work", str(tmp_path / "w")]) == 1
    assert not (tmp_path / "w").exists()


def test_dry_run_changes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IRIS_EVAL_DATA", "")  # main() sets it: put it back afterwards
    h = load()
    folders = ["--work", str(tmp_path / "w"), "--data-dir", str(data(tmp_path))]
    assert h.main(["--dry-run", "--only", "doctr", *folders]) == 0
    assert "2 pages" in capsys.readouterr().out and not (tmp_path / "w").exists()


def test_reads_only_held_out_pages_and_sends_only_totals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IRIS_EVAL_DATA", "")
    h = load()
    work = tmp_path / "w"
    commands: list[list[str]] = []

    def run(self: Any, cmd: list[str], env: dict[str, str] | None = None, log: Path | None = None) -> int:
        commands.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1]) if "--out" in cmd else None
        if out is not None and "--pages" in cmd:
            (out / "set").mkdir(parents=True)
            (out / "set" / "heldout0.json").write_text('{"text": "SECRET"}', encoding="utf-8")
            (out / "reader.json").write_text("{}", encoding="utf-8")
        elif out is not None:
            out.mkdir()
            (out / "results.json").write_text(json.dumps(
                {"schema": "s", "run": {}, "aggregates": {"heldout|ALL": {"cer": 0.1}},
                 "pages": [{"id": "set/heldout0"}]}), encoding="utf-8")
            (out / "summary.md").write_text("totals", encoding="utf-8")
        return 0

    monkeypatch.setattr(h.kitlib.Kit, "run", run)
    monkeypatch.setattr(h.kitlib, "ensure_env", lambda *a: tmp_path)
    monkeypatch.setattr(h.kitlib, "freeze", lambda *a: None)
    assert h.main([h.FLAG, "--only", "doctr", "--work", str(work), "--data-dir", str(data(tmp_path))]) == 0
    listed = [json.loads(ln)["key"] for ln in (work / "heldout" / "pages.jsonl").read_text().splitlines()]
    assert listed == ["heldout0", "heldout1"]
    score = commands[-1]
    assert score[score.index("--split") + 1] == "heldout" and h.FLAG in score
    (sent,) = work.glob("heldout-results-*.zip")
    with zipfile.ZipFile(sent) as z:
        content = "".join(z.read(n).decode() for n in z.namelist())
        assert "doctr/totals.json" in z.namelist()
    assert "0.1" in content and "SECRET" not in content and "heldout0" not in content
