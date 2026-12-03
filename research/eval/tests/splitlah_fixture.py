"""A synthetic SplitLah reference in the real format (``splitlah-independent-reference-draft-1``),
shaped like SplitLah's public ``reference-template.json``. All values are made up."""

from __future__ import annotations

import copy
from typing import Any

EV = {"kind": "printed", "location": "synthetic line"}
ABSENT = {"kind": "verified_absence", "location": "whole synthetic receipt"}


def known(value: Any, key: str = "value", **more: Any) -> dict[str, Any]:
    return {"state": "known", key: value, "evidence": EV, **more}


def unknown(key: str = "value", state: str = "not_yet_verified", **more: Any) -> dict[str, Any]:
    out = {"state": state, key: None, "evidence": ABSENT if state == "not_printed" else None}
    out.update(more)
    return out


def product(rid: str, name: str, qty: tuple[int, int], amount: int, unit_price: int | None = None) -> dict[str, Any]:
    return {
        "reference_row_id": rid,
        "description": known(name),
        "row_kind": known("purchase"),
        "quantity": known({"numerator": qty[0], "denominator": qty[1]},
                          unit_of_measure=known("each")),
        "unit_price": (known(unit_price, "value_cents", price_basis=unknown("quantity", unit_of_measure=None),
                             tax_treatment=unknown())
                       if unit_price is not None else
                       unknown("value_cents", price_basis=unknown("quantity", unit_of_measure=None),
                               tax_treatment=unknown())),
        "full_line_amount": known(amount, "value_cents", discount_treatment=known("before_discount"),
                                  tax_treatment=unknown()),
        "notes": "",
    }


def reference() -> dict[str, Any]:
    """A valid reference: 3 products, one discount, one service charge, GST, rounding, total."""
    return copy.deepcopy({
        "schema_version": "splitlah-independent-reference-draft-1",
        "approval_status": "pending_user_approval_do_not_label",
        "annotation": {
            "author_id": "synthetic", "verified_at": "", "written_independently_of_ocr": True,
            "receipt_id": known("SYN-001"), "partition": known("development"),
            "merchant_layout_group_id": known("synthetic-layout"),
            "photo_condition_tags": known(["crumpled", "low-light"]),
            "currency": known("SGD"), "notes": "",
        },
        "inventory_verification": {
            "all_product_rows_accounted_for": known(True),
            "all_returns_and_adjustments_accounted_for": known(True),
            "all_discounts_accounted_for": known(True),
            "all_charges_and_taxes_accounted_for": known(True),
            "absence_checks": [],
        },
        "products": [
            product("R1", "Synthetic  noodles", (2, 1), 900, 450),
            product("R2", "Synthetic tea", (3, 2), 270),
            product("R3", "Synthetic cake", (1, 3), 100),
        ],
        "discounts": [{
            "reference_adjustment_id": "D1", "description": known("Member discount"), "scope": known("receipt"),
            "applies_to_reference_row_ids": known(["R1"]), "printed_amount": known(-100, "value_cents"),
            "already_reflected_in_full_line_amounts": known(False), "financial_role": known("discount"),
            "notes": "",
        }],
        "returns_and_adjustments": [],
        "charges": [{
            "reference_charge_id": "C1", "kind": known("Service Charge"), "description": known("Svc chg"),
            "printed_amount": known(107, "value_cents"), "rate_basis_points": known(1000),
            "already_included_in_full_line_amounts": known(False), "notes": "",
        }],
        "gst": {"printed_amount": known(106, "value_cents"), "inclusion_mode": known("added"),
                "rate_basis_points": known(900), "notes": ""},
        "printed_payable_total": known(1283, "value_cents"),
        "independent_reference_notes": {"payment_and_change_context": unknown(), "unresolved_essential_fields": [],
                                        "adjudication_notes": ""},
        "eligibility": {"rubric_status": "draft_pending_user_approval", "primary_comparison": unknown(),
                        "affected_unscorable_assessments": [], "reasons": []},
        "preparation_extension": {
            "schema_version": "splitlah-batch2-reference-extension-proposal-1",
            "source": {"image_sha256": None, "reference_version": "", "model_access": "x", "scope": "owner_private"},
            "association_annotations": [],
            "rounding": {"inventory_complete": known(True), "adjustments": [{
                "reference_rounding_id": "X1", "label": known("Rounding"), "signed_amount": known(-1, "value_cents"),
                "application_stage": known("final"), "already_reflected_in_printed_payable_total": known(True),
                "notes": ""}]},
            "independently_calculated_payable_target": unknown("value_cents"),
        },
    })
