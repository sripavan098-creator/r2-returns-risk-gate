"""Tiered refund router and tone-matched customer resolution message generator."""

from __future__ import annotations


def route_action(decision: str) -> str:
    if decision == "auto_approve":
        return "INSTANT_REFUND"
    if decision == "inspect":
        return "HOLD_FOR_WAREHOUSE_QC"
    return "ESCALATE_FRAUD_REVIEW"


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
