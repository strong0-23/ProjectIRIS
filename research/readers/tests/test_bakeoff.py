"""The bake-off runner's pure parts: subset rule, candidate list, dry run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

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
        assert c.get("needs_decision") in (None, "lgpl-research-deps")


def test_committed_subset_list_matches_rule() -> None:
    b = load()
    path = ROOT / "research" / "bakeoff" / "subset-dev-wo002.json"
    data = json.loads(path.read_text())
    assert data["rule"] == b.SUBSET_RULE and data["per_group"] == b.SUBSET_PER_GROUP
    for g in data["groups"]:
        assert len(g["keys"]) <= b.SUBSET_PER_GROUP
        assert g["dataset"] != "private"
