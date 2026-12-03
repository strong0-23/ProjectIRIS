"""The private slot (O7): rule-based frozen split, seen list, ground truth and the SplitLah converter.
Synthetic files only."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from splitlah_fixture import ABSENT, known, reference

from iris_eval import private as pv
from iris_eval.private import (
    ASSIGN_FILE,
    PrivateDataError,
    load_private,
    load_seen,
    mark_seen,
    money,
    read_private_gt,
    rule_split,
    splitlah_to_gt,
    status,
    sync_assignments,
)
from iris_eval.splitlah import quantity_text, rate_text, validate_reference


def _photo(root: Path, rel: str, colour: tuple[int, int, int]) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), colour).save(p)
    return p


def _many(root: Path, n: int, cat: str = "receipts") -> list[Path]:
    return [_photo(root, f"{cat}/IMG_{i:03d}.png", (i % 256, i // 256, 7)) for i in range(n)]


def test_rule_is_deterministic_and_near_the_dev_fraction() -> None:
    import hashlib

    hashes = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(2000)]
    splits = [rule_split(h) for h in hashes]
    assert splits == [rule_split(h) for h in hashes]
    assert 0.55 < splits.count("dev") / len(splits) < 0.65


def test_first_sight_assigns_and_freezes(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    _many(root, 30)
    rec = sync_assignments(root, today="2026-11-23")
    assert len(rec["photos"]) == 30 and (root / ASSIGN_FILE).is_file()
    assert {v["reason"] for v in rec["photos"].values()} == {"rule"}
    before = {k: v["split"] for k, v in rec["photos"].items()}
    # Even if the rule's parameter changes later, frozen photos keep their split.
    d = json.loads((root / ASSIGN_FILE).read_text())
    d["dev_fraction"] = 0.01
    (root / ASSIGN_FILE).write_text(json.dumps(d))
    rec2 = sync_assignments(root)
    assert {k: v["split"] for k, v in rec2["photos"].items()} == before
    # A new photo is assigned once, with the stored parameter.
    _photo(root, "receipts/NEW.png", (1, 2, 3))
    rec3 = sync_assignments(root, today="2026-12-01")
    assert rec3["photos"]["receipts/NEW.png"]["first_seen"] == "2026-12-01"


def test_seen_list_forces_dev_and_moves_seen_heldout(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    photos = _many(root, 20)
    rec = sync_assignments(root)
    held = sorted(k for k, v in rec["photos"].items() if v["split"] == "heldout")
    assert held
    seen_file = tmp_path / "seen.txt"
    target_sha = rec["photos"][held[1]]["sha256"]
    seen_file.write_text(f"# photos agents saw\n{held[0].split('/')[1]}\n{target_sha.upper()}\n")
    rec2 = sync_assignments(root, load_seen(seen_file))
    for k in held[:2]:
        assert rec2["photos"][k]["split"] == "dev" and rec2["photos"][k]["reason"] == "seen-after-assignment"
    new = _photo(root, "receipts/seen_new.png", (9, 9, 9))
    seen_file.write_text("receipts/seen_new.png\n")
    rec3 = sync_assignments(root, load_seen(seen_file))
    assert rec3["photos"]["receipts/seen_new.png"]["reason"] == "seen"
    assert new.is_file() and len(photos) == 20


def test_renamed_photo_keeps_its_split(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    p = _photo(root, "invoices/a.png", (5, 5, 5))
    s1 = sync_assignments(root)["photos"]["invoices/a.png"]["split"]
    p.rename(root / "invoices" / "renamed.png")
    assert sync_assignments(root)["photos"]["invoices/renamed.png"]["split"] == s1


def test_unknown_folders_are_skipped_and_counts_have_no_names(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    _many(root, 5, "receipts")
    _photo(root, "holiday-snaps/x.png", (1, 1, 1))
    (root / "receipts" / "IMG_000.gt.json").write_text(json.dumps({"pairs": []}))
    st = status(root)
    assert st["skipped_folders"] == 1
    c = st["categories"]["receipts"]
    assert c["dev"] + c["heldout"] == 5 and c["with_gt"] == 1
    assert "IMG_" not in json.dumps(st)


def test_load_private_needs_ground_truth_and_reads_splitlah(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    photos = _many(root, 12)
    rec = sync_assignments(root)
    for p in photos:
        (p.parent / (p.name + ".gt.json")).write_text(json.dumps(reference()))  # <file name>.gt.json also accepted
    dev = load_private("dev", root, pv.SeenList.empty())
    held = load_private("heldout", root, pv.SeenList.empty())
    assert len(dev) + len(held) == 12
    want = {k.split("/")[1][:-4] for k, v in rec["photos"].items() if v["split"] == "dev"}
    assert {e.id.split("/")[-1] for e in dev} == want
    gt = read_private_gt(dev[0])
    assert gt["split"] == "dev" and gt["text"] is None and gt["conditions"] == ["crumpled", "low-light"]
    assert {"key": "Synthetic noodles", "field": "item_amount", "value": "9.00"} in gt["pairs"]  # type: ignore[operator]


# ------------------------------------------------------------------ SplitLah references (real format)


def test_splitlah_reference_converts_known_fields_only() -> None:
    ref = reference()
    ref["products"][1]["full_line_amount"] = {"state": "illegible", "value_cents": None, "evidence": None,
                                              "discount_treatment": known("none"), "tax_treatment": known("none")}
    ref["gst"]["printed_amount"] = {"state": "not_printed", "value_cents": None, "evidence": ABSENT}
    gt = splitlah_to_gt(ref)
    fields = [(p["field"], p["key"], p["value"]) for p in gt["pairs"]]
    assert ("item_name", None, "Synthetic noodles") in fields  # whitespace collapsed
    assert ("item_quantity", "Synthetic noodles", "2") in fields
    assert ("item_unit_price", "Synthetic noodles", "4.50") in fields
    assert ("item_amount", "Synthetic noodles", "9.00") in fields
    assert ("item_quantity", "Synthetic tea", "1.5") in fields
    assert not any(f == "item_amount" and k == "Synthetic tea" for f, k, _ in fields)  # illegible: left out
    assert ("item_quantity", "Synthetic cake", "1/3") in fields
    assert ("discount", "Member discount", "-1.00") in fields
    assert ("service_charge", "Svc chg", "1.07") in fields and ("service_charge_rate", "Svc chg", "10%") in fields
    assert not any(f == "gst" for f, _, _ in fields) and ("gst_rate", None, "9%") in fields  # not printed: no pair
    assert ("rounding", "Rounding", "-0.01") in fields and fields[-1] == ("total", None, "12.83")
    assert gt["text"] is None and gt["tables"] is None
    assert gt["source_attributes"] == {"format": "splitlah-independent-reference-draft-1", "currency": "SGD"}
    assert quantity_text({"numerator": 1, "denominator": 8}) == "0.125"
    assert quantity_text({"numerator": -5, "denominator": 4}) == "-1.25"
    assert quantity_text({"numerator": 6, "denominator": 3}) == "2"
    assert rate_text(950) == "9.5%" and money(-5) == "-0.05" and money(123456) == "1234.56"


def _mutated(change: Any) -> dict[str, Any]:
    ref = reference()
    change(ref)
    return ref


# Expected codes come from SplitLah's own reference-contract.mjs, run on the same synthetic mutations.
CONTRACT_CASES = [
    (lambda r: r["products"][0].__setitem__("row_kind", known("gift")), ("$.products.0.row_kind",
                                                                       "invalid_product_row_kind")),
    (lambda r: r["gst"]["printed_amount"].update(state="not_printed", value_cents=None, evidence=None),
     ("$.gst.printed_amount", "absence_requires_absence_evidence")),
    (lambda r: r["gst"]["printed_amount"].update(state="bogus"), ("$.gst.printed_amount", "invalid_reference_state")),
    (lambda r: r["printed_payable_total"].update(value_cents=4.5),
     ("$.printed_payable_total", "money_must_be_safe_integer_cents")),
    (lambda r: r["printed_payable_total"].update(evidence=None),
     ("$.printed_payable_total", "known_requires_independent_evidence")),
    (lambda r: r["products"][0]["quantity"].update(value={"numerator": 1, "denominator": 0}),
     ("$.products.0.quantity", "quantity_requires_exact_rational")),
    (lambda r: r.pop("charges"), ("$.charges", "required_structure_missing")),
    (lambda r: r.__setitem__("discounts", {}), ("$.discounts", "collection_must_be_array")),
    (lambda r: r["annotation"].__setitem__("written_independently_of_ocr", False),
     ("$.annotation", "prediction_derived_reference_forbidden")),
    (lambda r: r["products"].append(copy.deepcopy(r["products"][0])), ("$.products.3", "duplicate_reference_row_id")),
    (lambda r: r["products"][0].pop("unit_price"), ("$.products.0.unit_price", "required_product_field_missing")),
    (lambda r: r["annotation"]["currency"].update(value="  "), ("$.annotation.currency", "nonempty_string_required")),
    (lambda r: r["inventory_verification"]["all_discounts_accounted_for"].update(value="yes"),
     ("$.inventory_verification.all_discounts_accounted_for", "boolean_required")),
    (lambda r: r["gst"]["printed_amount"].update(state="illegible"),
     ("$.gst.printed_amount", "unknown_state_must_not_carry_value")),
    (lambda r: r["preparation_extension"]["source"].update(image_sha256="xyz"),
     ("$.preparation_extension.source", "invalid_image_sha256")),
]


@pytest.mark.parametrize("change,expected", CONTRACT_CASES)
def test_splitlah_contract_port(change: Any, expected: tuple[str, str]) -> None:
    errors = validate_reference(_mutated(change))
    assert expected in errors
    with pytest.raises(PrivateDataError, match=expected[1]):  # refused, with paths and codes only
        splitlah_to_gt(_mutated(change))


def test_splitlah_contract_accepts_the_fixture_and_refuses_other_formats() -> None:
    assert validate_reference(reference()) == []
    assert validate_reference([]) == [("$", "object_required")]
    with pytest.raises(PrivateDataError, match="schema_version"):  # the WO-003 guessed format is gone
        splitlah_to_gt({"items": [{"name": "X", "amount": 100}], "total": 100})
    empty = reference()
    for p in empty["products"]:
        for f in ("description", "quantity", "full_line_amount"):
            p[f] = {"state": "not_yet_verified", "value": None, "evidence": None}
        p["unit_price"] = {"state": "not_yet_verified", "value_cents": None, "evidence": None}
    empty["discounts"] = empty["charges"] = []
    empty["gst"] = {"printed_amount": {"state": "not_yet_verified", "value_cents": None}}
    empty["printed_payable_total"] = {"state": "not_yet_verified", "value_cents": None}
    empty["preparation_extension"]["rounding"]["adjustments"] = []
    with pytest.raises(PrivateDataError, match="no known values"):
        splitlah_to_gt(empty)


def test_convert_cli(tmp_path: Path) -> None:
    ref = tmp_path / "r.json"
    ref.write_text(json.dumps(reference()))
    out = tmp_path / "r.gt.json"
    assert pv.main(["convert-splitlah", str(ref), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["schema"] == "iris-gt/1"
    ref.write_text(json.dumps({"items": []}))
    assert pv.main(["convert-splitlah", str(ref), "--out", str(out)]) == 1


# ------------------------------------------------------------------ flat folders, mark-seen


def test_flat_folder_photos_take_a_category(tmp_path: Path) -> None:
    root = tmp_path / "priv"
    for i in range(4):
        _photo(root, f"Receipt{i}.png", (i, 1, 1))
    _photo(root, "forms/F1.png", (9, 9, 9))  # category folders still work alongside
    rec = sync_assignments(root)
    assert set(rec["photos"]) == {"Receipt0.png", "Receipt1.png", "Receipt2.png", "Receipt3.png", "forms/F1.png"}
    st = status(root)
    assert sum(st["categories"]["receipts"][s] for s in ("dev", "heldout")) == 4 and st["flat_photos"] == 4
    assert set(status(root, category="invoices")["categories"]) == {"invoices", "forms"}
    (root / "iris-private.json").write_text(json.dumps({"category": "phone-photos-hard"}))
    assert set(status(root)["categories"]) == {"phone-photos-hard", "forms"}
    (root / "iris-private.json").write_text(json.dumps({"category": "holiday"}))
    with pytest.raises(PrivateDataError, match="unknown private category"):
        status(root)
    (root / "iris-private.json").unlink()
    for i in range(4):
        (root / f"Receipt{i}.png.gt.json").write_text(json.dumps(reference()))
    entries = load_private("dev", root, pv.SeenList.empty()) + load_private("heldout", root, pv.SeenList.empty())
    assert sorted(e.id for e in entries) == [f"private/receipts/Receipt{i}" for i in range(4)]
    # A flat photo moved into a category folder keeps its frozen split.
    split0 = rec["photos"]["Receipt0.png"]["split"]
    (root / "receipts").mkdir()
    (root / "Receipt0.png").rename(root / "receipts" / "Receipt0.png")
    assert sync_assignments(root)["photos"]["receipts/Receipt0.png"]["split"] == split0


def test_mark_seen_makes_every_current_photo_dev(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OCR_PRIVATE_SEEN", raising=False)
    root = tmp_path / "priv"
    for i in range(20):
        _photo(root, f"IMG_{i:03d}.png", (i, 3, 3))
    rec = sync_assignments(root, today="2026-12-01")
    held = sum(1 for v in rec["photos"].values() if v["split"] == "heldout")
    assert held
    out = mark_seen(root, today="2026-12-03")
    assert out == {"photos": 20, "added_to_seen_list": 20, "moved_heldout_to_dev": held, "heldout_left": 0}
    rec2 = json.loads((root / ASSIGN_FILE).read_text())
    assert all(v["split"] == "dev" for v in rec2["photos"].values())
    assert (root / ".iris-seen.txt").is_file()
    assert mark_seen(root)["added_to_seen_list"] == 0  # idempotent
    # A photo added later is assigned by the rule again (it was not seen).
    _photo(root, "NEW.png", (200, 1, 2))
    assert sync_assignments(root, load_seen(None, root))["photos"]["NEW.png"]["reason"] == "rule"
    monkeypatch.setenv("OCR_PRIVATE_DATA", str(root))
    assert pv.main(["mark-seen"]) == 0


# ------------------------------------------------------------------ location data


def _gps_jpeg(path: Path, orientation: int = 1, size: tuple[int, int] = (48, 32)) -> None:
    im = Image.new("RGB", size, (30, 120, 200))
    for x in range(size[0]):
        im.putpixel((x, x % size[1]), (250, 10, 10))
    ex = Image.Exif()
    ex[0x010F] = "SyntheticMaker"
    ex[0x0112] = orientation
    gps = ex.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (1.0, 17.0, 31.0)
    gps[3] = "E"
    gps[4] = (103.0, 51.0, 2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", exif=ex.tobytes(), icc_profile=b"synthetic-icc" * 4, comment=b"synthetic comment")
    path.write_bytes(path.read_bytes() + b"synthetic trailer after EOI")


def _gps_of(data: bytes) -> dict[int, Any]:
    with Image.open(io.BytesIO(data)) as im:
        return dict(im.getexif().get_ifd(0x8825))


def test_private_photos_are_handed_on_without_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "priv"
    _gps_jpeg(root / "Receipt1.jpg")
    _gps_jpeg(root / "Receipt2.jpg", orientation=6)
    Image.new("RGB", (10, 10)).save(root / "Receipt3.png", exif=Image.open(root / "Receipt1.jpg").getexif().tobytes())
    (root / "Receipt4.heic").write_bytes(b"not decodable here")
    for n in range(1, 5):
        (root / f"Receipt{n}.gt.json").write_text(json.dumps(reference()))
    originals = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
    assert _gps_of((root / "Receipt1.jpg").read_bytes())
    st = status(root)
    assert st["photos_with_gps"] == 3 and st["photos_not_checked_for_gps"] == 1
    mark_seen(root)  # all dev, so every photo is handed on
    entries = load_private("dev", root)
    assert sorted(e.id for e in entries) == ["private/receipts/Receipt1", "private/receipts/Receipt2",
                                              "private/receipts/Receipt3"]  # the HEIC is left out, never copied raw
    for e in entries:
        img = Path(e.image)
        assert img.parent == root / ".iris-clean"
        data = img.read_bytes()
        assert _gps_of(data) == {}
        assert b"SyntheticMaker" not in data and b"synthetic-icc" not in data and b"synthetic comment" not in data
        assert b"synthetic trailer" not in data
        with Image.open(img) as im:
            assert not im.getexif() and "icc_profile" not in im.info
    by_id = {e.id: Path(e.image) for e in entries}
    with Image.open(by_id["private/receipts/Receipt1"]) as a, Image.open(root / "Receipt1.jpg") as b:
        assert a.size == b.size and a.tobytes() == b.tobytes()  # upright JPEG: identical pixels
    with Image.open(by_id["private/receipts/Receipt2"]) as a:
        assert a.size == (32, 48)  # orientation 6 applied before stripping
    # The originals were never modified.
    assert originals == {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in originals}
    assert status(root)["photos_with_gps"] == 3

    # The dev export carries the clean copies only.
    from iris_eval.export import plan_export, write_export

    monkeypatch.setenv("OCR_PRIVATE_DATA", str(root))
    plan = plan_export([], include_private=True)
    out = write_export(plan, tmp_path / "x.zip")
    with zipfile.ZipFile(out) as z:
        imgs = [n for n in z.namelist() if n.startswith("images/private/")]
        assert len(imgs) == 3
        for n in imgs:
            assert _gps_of(z.read(n)) == {} and b"SyntheticMaker" not in z.read(n)
