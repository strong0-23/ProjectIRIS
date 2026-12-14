"""The bake-off runner's pure parts: subset rule, candidate list, dry run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bakeoff", ROOT / "research" / "bakeoff" / "bakeoff.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bakeoff"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_subset_rule_is_per_group_and_content_blind() -> None:
    b = load()
    entries = [{"dataset": d, "key": f"k{i}", "category": c} for d, c in (("a", "x"), ("b", "y")) for i in range(25)]
    sub = b.subset(entries, 10)
    assert len(sub) == 20
    for d in ("a", "b"):
        keys = [e["key"] for e in sub if e["dataset"] == d]
        ranked = sorted((f"k{i}" for i in range(25)),
                        key=lambda k: hashlib.sha256(f"iris-wo002-subset/1:{d}:{k}".encode()).hexdigest())
        assert keys == ranked[:10]
    assert b.subset(list(reversed(entries)), 10) == sub  # input order does not matter


def test_candidates_point_at_existing_readers() -> None:
    cands = json.loads((ROOT / "research" / "bakeoff" / "candidates.json").read_text())["candidates"]
    names = [c["name"] for c in cands]
    assert len(names) == len(set(names))
    for c in cands:
        assert (ROOT / "research" / "readers" / c["reader"] / "reader.py").is_file()
        assert (ROOT / "research" / "readers" / c["reader"] / c["requirements"]).is_file()
        assert c["pages"] in ("full", "subset") and c["device"] in ("cpu", "cuda")
        assert "needs_decision" not in c  # decision D1: no candidate waits for a licence decision


def test_no_lgpl_path_left() -> None:
    """Decision D1 (DECISIONS E23): no reader installs paddleocr or paddlex, and no option brings them back."""
    for req in (ROOT / "research" / "readers").glob("*/requirements*.txt"):
        names = {ln.split("==")[0].split("[")[0].strip().lower() for ln in req.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")}
        assert not names & {"paddleocr", "paddlex", "paddlepaddle", "python-bidi", "crc32c", "cssutils", "premailer"}
    assert "lgpl" not in (ROOT / "research" / "bakeoff" / "bakeoff.py").read_text(encoding="utf-8").lower()


def test_shared_models_folder() -> None:
    b = load()
    kit = b.Kit(Path("w"), True, "3.13")
    assert b.models_dir(kit, {"name": "x"}) == Path("w") / "models" / "x"
    assert b.models_dir(kit, {"name": "x", "models": "shared"}) == Path("w") / "models" / "shared"


def test_resumed_run_keeps_the_gpu_peak(tmp_path: Path) -> None:
    b = load()
    f = tmp_path / "gpu.json"
    b.save_gpu(f, {"gpu_peak_delta_mb": 4000, "wall_seconds_this_run": 100})
    b.save_gpu(f, {"gpu_peak_delta_mb": 0, "wall_seconds_this_run": 1})  # every page was already read
    assert json.loads(f.read_text()) == {"gpu_peak_delta_mb": 4000, "wall_seconds_this_run": 1}
    b.save_gpu(f, {"gpu_peak_delta_mb": 5000, "wall_seconds_this_run": 2})
    assert json.loads(f.read_text())["gpu_peak_delta_mb"] == 5000


def test_smoke_fails_a_candidate_that_reads_no_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Florence-2 returned an empty page and the smoke test called it ok."""
    b = load()
    page = {"dataset": "d", "key": "k", "image": "k.png"}
    lines: list[dict[str, str]] = []

    class FakeKit:
        work, env, python = tmp_path, dict[str, str](), "python"

        def say(self, text: str) -> None:
            pass

        def run(self, cmd: list[str], env: dict[str, str], log: Path) -> int:
            if "--out" in cmd:  # the reader's reading run
                out = Path(cmd[cmd.index("--out") + 1])
                (out / "d").mkdir(parents=True)
                doc = {"source": {"timings": {"totalSeconds": 1.0}}, "pages": [{"blocks": [{"lines": lines}]}]}
                (out / "d" / "k.json").write_text(json.dumps(doc), encoding="utf-8")
                meta = {"models": [{"sha256": "0", "sizeBytes": 1}], "load_seconds_this_run": 1.0,
                        "read_seconds_this_run": 2.5}
                (out / "reader.json").write_text(json.dumps(meta), encoding="utf-8")
            return 0

    def fake_score(kit: object, name: str, preds: Path, datasets: object, private: object, pages: Path,
                   out: Path) -> int:
        out.mkdir()
        (out / "results.json").write_text('{"aggregates": {"dev|ALL": {"cer": 0.0}}}', encoding="utf-8")
        return 0

    monkeypatch.setattr(b, "ensure_env", lambda *a: tmp_path)
    monkeypatch.setattr(b, "freeze", lambda *a: None)
    monkeypatch.setattr(b, "reader_cmd", lambda *a: ["reader"])
    monkeypatch.setattr(b, "score", fake_score)
    cand = {"name": "c", "device": "cpu"}
    assert b.smoke_candidate(FakeKit(), cand, page)["status"].startswith("FAILED")
    lines.append({"text": "Total"})
    r = b.smoke_candidate(FakeKit(), cand, page)
    assert (r["status"], r["characters"], r["seconds_first_read"]) == ("ok", 5, 1.5)


def test_smoke_page_is_public_dev_and_table_is_complete(tmp_path: Path) -> None:
    b = load()
    listed = json.loads((ROOT / "research" / "bakeoff" / "subset-dev-wo002.json").read_text())
    assert any(g["dataset"] == b.SMOKE_PAGE[0] and b.SMOKE_PAGE[1] in g["keys"] for g in listed["groups"])
    ok = {"name": "a", "installed": True, "models_hashed": True, "gpu_used": False, "seconds_first_read": 2.0,
          "seconds_warm_read": 1.0, "gpu_peak_delta_mb": 40, "peak_ram_mb": 500, "cer": 0.05, "teds": None,
          "status": "ok"}
    (tmp_path / "smoke" / "a").mkdir(parents=True)
    (tmp_path / "smoke" / "a" / "smoke.json").write_text(json.dumps(ok), encoding="utf-8")
    screen = b.smoke_screen(tmp_path, [{"name": "a"}, {"name": "b"}]).splitlines()
    assert screen[2].split()[1:8] == ["yes", "yes", "no", "2.00", "1.00", "-", "-"]  # no VRAM figure without GPU use
    assert screen[3].split(None, 1) == ["b", "not tested"]


def test_committed_subset_list_matches_rule() -> None:
    b = load()
    path = ROOT / "research" / "bakeoff" / "subset-dev-wo002.json"
    data = json.loads(path.read_text())
    assert data["rule"] == b.SUBSET_RULE and data["per_group"] == b.SUBSET_PER_GROUP
    for g in data["groups"]:
        assert len(g["keys"]) <= b.SUBSET_PER_GROUP
        assert g["dataset"] != "private"
