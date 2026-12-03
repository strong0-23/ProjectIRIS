"""SplitLah owner references (``splitlah-independent-reference-draft-1``) to ``iris-gt/1``.

The format is SplitLah's verified-reference format (``tools/receipt-regression/reference-format``
in the SplitLah repository: ``reference-template.json`` and the validator
``reference-contract.mjs``). Every field is ``{state, value | value_cents | quantity..., evidence}``;
``state`` is ``known``, ``not_printed``, ``illegible``, ``not_applicable`` or
``not_yet_verified``. Only ``known`` fields carry a value, and only they become ground truth
(``unknownReferenceCredit: false``): a field in any other state is left out, so it is neither
credited nor penalised.

``validate_reference`` is a line-by-line port of ``validateReference`` from the contract; it
returns paths and codes only, never values. A reference that fails it is refused.

Conversion (key-value ground truth only; ``text`` and ``tables`` are not annotated):

| reference field (known)                          | pair ``field``     | ``key``                 |
|--------------------------------------------------|--------------------|-------------------------|
| ``products[].description``                       | ``item_name``      | -                       |
| ``products[].quantity`` (exact rational)         | ``item_quantity``  | the item's description  |
| ``products[].unit_price``                        | ``item_unit_price``| the item's description  |
| ``products[].full_line_amount``                  | ``item_amount``    | the item's description  |
| ``discounts[].printed_amount``                   | ``discount``       | its description         |
| ``returns_and_adjustments[].printed_amount``     | ``adjustment``     | its description         |
| ``charges[].printed_amount``                     | from ``kind`` (1)  | its description         |
| ``charges[].rate_basis_points``                  | ``<that field>_rate`` | its description      |
| ``gst.printed_amount`` / ``gst.rate_basis_points``| ``gst`` / ``gst_rate`` | -                  |
| ``printed_payable_total``                        | ``total``          | -                       |
| ``preparation_extension.rounding.adjustments[].signed_amount`` | ``rounding`` | its label      |

(1) ``kind`` mapped to ``service_charge``, ``gst``, ``tax``, ``discount``, ``rounding`` or
``subtotal`` (``CHARGE_FIELDS``); any other kind becomes ``charge``.

Money is integer cents, written as a canonical two-decimal string (``1070 -> "10.70"``). A
quantity ``{numerator, denominator}`` is written as a decimal when it has one (``3/2 -> "1.5"``),
otherwise as ``"n/d"``. A rate in basis points becomes a percentage (``900 -> "9%"``). Known
``annotation.photo_condition_tags`` become ``conditions``; a known ``annotation.currency`` goes to
``source_attributes``. Other sections (eligibility, inventory checks, notes, extensions other than
rounding) are not ground truth and are ignored.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from .gt import GT_SCHEMA

SPLITLAH_SCHEMA = "splitlah-independent-reference-draft-1"
STATES = ("known", "not_printed", "illegible", "not_applicable", "not_yet_verified")
_PAYLOAD_KEYS = ("value", "value_cents", "verified_absent", "quantity", "unit_of_measure")
_EVIDENCE_KINDS = {"printed", "independent_user_verification", "verified_absence"}
_STRING_FIELDS = re.compile(r"\.(receipt_id|partition|merchant_layout_group_id|currency|description|row_kind|"
                            r"inclusion_mode|scope|financial_role|kind|application_stage|label|tax_treatment|"
                            r"discount_treatment|unit_of_measure)$")
_BOOLEAN_FIELDS = re.compile(r"\.(all_product_rows_accounted_for|all_returns_and_adjustments_accounted_for|"
                             r"all_discounts_accounted_for|all_charges_and_taxes_accounted_for|inventory_complete|"
                             r"already_reflected_in_full_line_amounts|already_included_in_full_line_amounts|"
                             r"already_reflected_in_printed_payable_total|discriminates_product_from_neighbours|"
                             r"primary_comparison)$")
_SHA = re.compile(r"^[a-f0-9]{64}$", re.IGNORECASE)
_MAX_SAFE = 2**53 - 1
CHARGE_FIELDS = {"service": "service_charge", "service_charge": "service_charge", "svc": "service_charge",
                 "gst": "gst", "tax": "tax", "vat": "tax", "sales_tax": "tax", "discount": "discount",
                 "rounding": "rounding", "subtotal": "subtotal"}


class ReferenceError_(ValueError):  # noqa: N801 - "ReferenceError" is a builtin
    pass


def is_reference(d: Any) -> bool:
    return isinstance(d, dict) and d.get("schema_version") == SPLITLAH_SCHEMA


# ---------------------------------------------------------------------- the contract, ported


def _is_int(v: Any) -> bool:  # Number.isSafeInteger
    if isinstance(v, bool):
        return False
    if isinstance(v, float):
        return v.is_integer() and abs(v) <= _MAX_SAFE
    return isinstance(v, int) and abs(v) <= _MAX_SAFE


def _rational(q: Any) -> bool:
    return isinstance(q, dict) and _is_int(q.get("numerator")) and _is_int(q.get("denominator")) \
        and q["denominator"] > 0


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _evidence_ok(ev: Any, kind: str | None = None) -> bool:
    if not isinstance(ev, dict):
        return False
    if (ev.get("kind") != kind) if kind else (ev.get("kind") not in _EVIDENCE_KINDS):
        return False
    return _nonempty_str(ev.get("location"))


def _is_state_obj(v: Any) -> bool:  # typeof object[key]?.state === 'string'
    return isinstance(v, dict) and isinstance(v.get("state"), str)


def _obj(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _known(field: Any) -> bool:
    return isinstance(field, dict) and field.get("state") == "known"


def validate_reference(ref: Any, require_completed_identity: bool = False) -> list[tuple[str, str]]:
    """``validateReference`` from SplitLah's ``reference-contract.mjs``: ``(path, code)`` pairs."""
    errors: list[tuple[str, str]] = []

    def error(path: str, code: str) -> None:
        errors.append((path, code))

    if not isinstance(ref, dict):
        return [("$", "object_required")]

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}.{i}")
            return
        if not isinstance(obj, dict) or not obj:
            return
        if "state" in obj:
            state = obj["state"]
            if state not in STATES:
                error(path, "invalid_reference_state")
            payloads = [k for k in _PAYLOAD_KEYS if k in obj]
            if not payloads:
                error(path, "state_requires_payload")
            if state != "known" and any(obj[k] is not None and not _is_state_obj(obj[k]) for k in payloads):
                error(path, "unknown_state_must_not_carry_value")
            if state == "known":
                values = [k for k in payloads if not _is_state_obj(obj[k])]
                if not values or any(obj[k] is None for k in values):
                    error(path, "known_requires_value")
                if not _evidence_ok(obj.get("evidence")):
                    error(path, "known_requires_independent_evidence")
                if "value_cents" in obj and not _is_int(obj["value_cents"]):
                    error(path, "money_must_be_safe_integer_cents")
                if "value" in obj and _STRING_FIELDS.search(path) and not _nonempty_str(obj["value"]):
                    error(path, "nonempty_string_required")
                if "value" in obj and _BOOLEAN_FIELDS.search(path) and not isinstance(obj["value"], bool):
                    error(path, "boolean_required")
                if path.endswith(".quantity") and "value" in obj and not _rational(obj["value"]):
                    error(path, "quantity_requires_exact_rational")
                if "quantity" in obj and (not _rational(obj["quantity"]) or obj["quantity"]["numerator"] <= 0
                                          or not _nonempty_str(obj.get("unit_of_measure"))):
                    error(path, "basis_requires_positive_exact_quantity_and_unit")
                if path.endswith("rate_basis_points") and not _is_int(obj.get("value")):
                    error(path, "rate_requires_integer_basis_points")
                if path.endswith(".inclusion_mode") and obj.get("value") not in ("included", "added", "mixed"):
                    error(path, "invalid_gst_inclusion_mode")
                if path.endswith(".row_kind") and obj.get("value") not in ("purchase", "return"):
                    error(path, "invalid_product_row_kind")
                if path.endswith(".scope") and obj.get("value") not in ("item", "receipt"):
                    error(path, "invalid_discount_scope")
            if require_completed_identity and state != "not_yet_verified" and not _evidence_ok(obj.get("evidence")):
                error(path, "verified_state_requires_evidence")
            if state == "not_printed" and not _evidence_ok(obj.get("evidence"), "verified_absence"):
                error(path, "absence_requires_absence_evidence")
        for k, v in obj.items():
            walk(v, f"{path}.{k}")

    walk(ref, "$")
    for key in ("annotation", "inventory_verification", "products", "discounts", "returns_and_adjustments",
                "charges", "gst", "printed_payable_total"):
        if ref.get(key) is None:
            error(f"$.{key}", "required_structure_missing")
    for key in ("products", "discounts", "returns_and_adjustments", "charges"):
        if not isinstance(ref.get(key), list):
            error(f"$.{key}", "collection_must_be_array")
    annotation = _obj(ref.get("annotation"))
    if annotation.get("written_independently_of_ocr") is False:
        error("$.annotation", "prediction_derived_reference_forbidden")
    ids: set[Any] = set()
    for i, product in enumerate(ref["products"] if isinstance(ref.get("products"), list) else []):
        if not isinstance(product, dict):
            error(f"$.products.{i}", "product_object_required")
            continue
        for fld in ("description", "row_kind", "quantity", "unit_price", "full_line_amount"):
            f = product.get(fld)
            if not f or not isinstance(f, dict) or f.get("state") not in STATES:
                error(f"$.products.{i}.{fld}", "required_product_field_missing")
        rid = product.get("reference_row_id")
        if rid and rid in ids:
            error(f"$.products.{i}", "duplicate_reference_row_id")
        ids.add(rid if isinstance(rid, str | int | float) or rid is None else repr(rid))
        if require_completed_identity and not rid:
            error(f"$.products.{i}", "reference_row_id_required")
    if require_completed_identity:
        if annotation.get("written_independently_of_ocr") is not True:
            error("$.annotation", "independence_not_verified")
        for fld in ("receipt_id", "partition", "merchant_layout_group_id"):
            if not _known(annotation.get(fld)):
                error(f"$.annotation.{fld}", "identity_not_verified")
    ext = ref.get("preparation_extension")
    if isinstance(ext, dict) and ext:
        src = _obj(ext.get("source"))
        image_hash = src.get("image_sha256")
        if image_hash is not None and not (isinstance(image_hash, str) and _SHA.match(image_hash)):
            error("$.preparation_extension.source", "invalid_image_sha256")
        for i, ann in enumerate(ext.get("association_annotations") or []):
            if not isinstance(ann, dict):
                continue
            anchor = _obj(ann.get("original_source_anchor"))
            if not _known(anchor):
                continue
            where = f"$.preparation_extension.association_annotations.{i}"
            value = _obj(anchor.get("value"))
            sha = value.get("image_sha256")
            if not (isinstance(sha, str) and _SHA.match(sha)) or sha != image_hash:
                error(where, "anchor_image_identity_mismatch")
            boxes = value.get("regions")
            if not isinstance(boxes, list) or not boxes or any(
                    not isinstance(b, list) or len(b) != 4
                    or any(isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 1 for v in b)
                    or b[2] <= b[0] or b[3] <= b[1] for b in boxes):
                error(where, "normalised_source_region_required")
            if not ann.get("reference_row_id") or ann.get("reference_row_id") not in ids:
                error(where, "anchor_reference_row_missing")
            if ann.get("independently_written_before_predictions") is not True:
                error(where, "anchor_independence_unverified")
    return errors


# ---------------------------------------------------------------------- conversion


def money(cents: int) -> str:
    """Integer cents as the canonical printed amount: ``1070 -> "10.70"``, ``-100 -> "-1.00"``."""
    cents = int(cents)
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100}.{abs(cents) % 100:02d}"


def quantity_text(q: dict[str, Any]) -> str:
    """``{numerator, denominator}`` as a decimal when it has an exact one, else ``"n/d"``."""
    f = Fraction(int(q["numerator"]), int(q["denominator"]))
    d = f.denominator
    twos = fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        return f"{f.numerator}/{f.denominator}"
    places = max(twos, fives)
    if places == 0:
        return str(f.numerator)
    scaled = abs(f.numerator) * 10**places // f.denominator
    text = f"{scaled // 10**places}.{scaled % 10**places:0{places}d}".rstrip("0").rstrip(".")
    return ("-" if f < 0 else "") + text


def rate_text(basis_points: int) -> str:
    bp = int(basis_points)
    return f"{bp // 100}%" if bp % 100 == 0 else f"{bp / 100:g}%"


def _value(field: Any, key: str = "value") -> Any:
    return field.get(key) if _known(field) else None


def _text(field: Any) -> str | None:
    v = _value(field)
    return " ".join(v.split()) if isinstance(v, str) and v.strip() else None


def _charge_field(kind: str | None) -> str:
    if not kind:
        return "charge"
    return CHARGE_FIELDS.get(re.sub(r"[\s\-]+", "_", kind.strip().lower()), "charge")


def reference_to_gt(ref: dict[str, Any]) -> dict[str, Any]:
    """Convert one validated reference (see the module text). Raises when it is invalid."""
    if not is_reference(ref):
        raise ReferenceError_(f"not a {SPLITLAH_SCHEMA} reference (schema_version)")
    errors = validate_reference(ref)
    if errors:
        shown = "; ".join(f"{p} {c}" for p, c in errors[:8])
        raise ReferenceError_(f"reference fails the SplitLah contract ({len(errors)} errors): {shown}")
    pairs: list[dict[str, Any]] = []

    def add(field: str, value: str, key: str | None = None) -> None:
        pairs.append({"key": key, "field": field, "value": value})

    for p in ref["products"]:
        name = _text(p.get("description"))
        if name:
            add("item_name", name)
        q = _value(p.get("quantity"))
        if q is not None:
            add("item_quantity", quantity_text(q), name)
        up = _value(p.get("unit_price"), "value_cents")
        if up is not None:
            add("item_unit_price", money(up), name)
        amt = _value(p.get("full_line_amount"), "value_cents")
        if amt is not None:
            add("item_amount", money(amt), name)
    for d in ref["discounts"]:
        amt = _value(d.get("printed_amount"), "value_cents")
        if amt is not None:
            add("discount", money(amt), _text(d.get("description")))
    for r in ref["returns_and_adjustments"]:
        amt = _value(r.get("printed_amount"), "value_cents")
        if amt is not None:
            add("adjustment", money(amt), _text(r.get("description")))
    for c in ref["charges"]:
        fld = _charge_field(_text(c.get("kind")))
        label = _text(c.get("description"))
        amt = _value(c.get("printed_amount"), "value_cents")
        if amt is not None:
            add(fld, money(amt), label)
        rate = _value(c.get("rate_basis_points"))
        if rate is not None:
            add(f"{fld}_rate", rate_text(rate), label)
    gst = _obj(ref["gst"])
    amt = _value(gst.get("printed_amount"), "value_cents")
    if amt is not None:
        add("gst", money(amt))
    rate = _value(gst.get("rate_basis_points"))
    if rate is not None:
        add("gst_rate", rate_text(rate))
    ext = _obj(ref.get("preparation_extension"))
    rounding = _obj(ext.get("rounding"))
    for adj in rounding.get("adjustments") or []:
        if isinstance(adj, dict):
            amt = _value(adj.get("signed_amount"), "value_cents")
            if amt is not None:
                add("rounding", money(amt), _text(adj.get("label")))
    total = _value(ref["printed_payable_total"], "value_cents")
    if total is not None:
        add("total", money(total))
    if not pairs:
        raise ReferenceError_("reference has no known values to score")
    ann = _obj(ref["annotation"])
    tags = _value(ann.get("photo_condition_tags"))
    conditions = [str(t) for t in tags] if isinstance(tags, list) else []
    return {"schema": GT_SCHEMA, "conditions": conditions, "text": None, "tables": None, "pairs": pairs,
            "source_attributes": {"format": SPLITLAH_SCHEMA, "currency": _text(ann.get("currency"))}}
