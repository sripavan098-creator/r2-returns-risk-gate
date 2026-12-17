"""Tiered refund router, genuine grievance fast-lane, cluster reason codes, and resolution messages."""

from __future__ import annotations


def route_action(decision: str) -> str:
    if decision == "auto_approve":
        return "INSTANT_REFUND"
    if decision == "inspect":
        return "HOLD_FOR_WAREHOUSE_QC"
    return "ESCALATE_FRAUD_REVIEW"


def classify_reason_codes(
    decision: str,
    is_fit_signal: bool = False,
    is_quality_signal: bool = False,
    is_wrong_item: bool = False,
    prior_same_text: int = 0,
    prior_returns_30d: int = 0,
    shared_cluster_links: int = 0,
) -> tuple[list[str], bool]:
    """Return (reason_codes, genuine_fast_lane)."""
    codes: list[str] = []
    if is_fit_signal:
        codes.append("SIZE_MISMATCH_FIT")
    if is_quality_signal:
        codes.append("QUALITY_DEFECT_CLAIM")
    if is_wrong_item:
        codes.append("WRONG_ITEM_FULFILMENT")
    if prior_same_text >= 1:
        codes.append("REPEATED_TEXT_BURST")
    if prior_returns_30d >= 2:
        codes.append("HIGH_RETURN_VELOCITY")
    if shared_cluster_links >= 2:
        codes.append("SHARED_CLUSTER_LINK")
    if not codes:
        codes.append("STANDARD_RISK_PROFILE")

    fast_lane = (decision == "auto_approve") and (is_fit_signal or is_quality_signal or is_wrong_item) and shared_cluster_links < 2
    return codes, fast_lane


def customer_resolution_message(decision: str, category: str, is_fit_signal: bool) -> str:
    if decision == "auto_approve":
        if is_fit_signal:
            return (
                f"Your {category} return is approved! We've initiated your instant refund and "
                "recommend checking our updated size chart for a better fit next time."
            )
        return f"Your {category} return is approved and your refund has been initiated."
    if decision == "inspect":
        return (
            "Your return pickup is scheduled. Your refund will be processed promptly once our "
            "warehouse quality check is completed."
        )
    return (
        "Your return request is currently under specialist verification. Our support team will "
        "update you within 24 hours."
    )
