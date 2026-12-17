"""Unit tests for r2-returns-risk-gate."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "FULL_CODE" / "src"
R2_KIT = Path("/Users/ksruzanroy/.gemini/antigravity/scratch/R2_Returns_Fraud_vs_Genuine_Grievance")

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from features import build_features  # noqa: E402
from model import route_and_justify  # noqa: E402
from router import classify_reason_codes, customer_resolution_message, route_action  # noqa: E402


class TestReturnsRiskGate(unittest.TestCase):
    def test_causal_history_no_future_leakage(self) -> None:
        policy = json.loads((ROOT / "FULL_CODE" / "config" / "risk_policy.json").read_text(encoding="utf-8"))
        df = pd.DataFrame([
            {
                "return_id": "RET-1", "order_id": "ORD-1", "customer_id": "CUS-1", "product_id": "PRD-1",
                "category": "Women Ethnic", "sub_category": "kurta", "size_ordered": "M",
                "order_date": "2026-01-01", "delivery_date": "2026-01-05", "return_request_date": "2026-01-08",
                "delivery_days": 4, "days_since_delivery": 3, "order_value_inr": 1000, "item_price_inr": 1000,
                "discount_pct": 0, "items_in_order": 1, "payment_method": "UPI", "fulfilment_centre": "FC-1",
                "customer_tenure_days": 200, "prior_orders_count": 2, "prior_return_rate": 0.0,
                "customer_reason": "size is too tight please exchange",
            },
            {
                "return_id": "RET-2", "order_id": "ORD-2", "customer_id": "CUS-1", "product_id": "PRD-2",
                "category": "Women Ethnic", "sub_category": "kurta", "size_ordered": "M",
                "order_date": "2026-01-10", "delivery_date": "2026-01-14", "return_request_date": "2026-01-20",
                "delivery_days": 4, "days_since_delivery": 6, "order_value_inr": 1200, "item_price_inr": 1200,
                "discount_pct": 0, "items_in_order": 1, "payment_method": "UPI", "fulfilment_centre": "FC-1",
                "customer_tenure_days": 212, "prior_orders_count": 3, "prior_return_rate": 0.333,
                "customer_reason": "size is too tight please exchange",
            },
        ])
        products = pd.DataFrame([{"product_id": "PRD-1", "price_inr": 1000, "size_chart_id": "", "fabric": "cotton", "fit_type": "regular", "gender": "women", "available_sizes": "M"},
                                 {"product_id": "PRD-2", "price_inr": 1200, "size_chart_id": "", "fabric": "cotton", "fit_type": "regular", "gender": "women", "available_sizes": "M"}])
        sc = pd.DataFrame(columns=["size_chart_id", "size", "chest_cm", "waist_cm", "foot_length_cm"])
        feat, _ = build_features(df, products, sc, policy)
        self.assertEqual(feat.loc[0, "prior_returns_30d"], 0.0)
        self.assertEqual(feat.loc[0, "prior_same_text_count"], 0.0)
        self.assertEqual(feat.loc[1, "prior_returns_30d"], 1.0)
        self.assertEqual(feat.loc[1, "prior_same_text_count"], 1.0)

    def test_router_and_resolution_messages(self) -> None:
        self.assertEqual(route_action("auto_approve"), "INSTANT_REFUND")
        self.assertEqual(route_action("inspect"), "HOLD_FOR_WAREHOUSE_QC")
        self.assertEqual(route_action("escalate"), "ESCALATE_FRAUD_REVIEW")
        msg = customer_resolution_message("auto_approve", "Women Ethnic", True)
        self.assertIn("size chart", msg)
        codes, fast_lane = classify_reason_codes("auto_approve", is_fit_signal=True)
        self.assertIn("SIZE_MISMATCH_FIT", codes)
        self.assertTrue(fast_lane)
        codes_ab, fast_ab = classify_reason_codes("inspect", shared_cluster_links=4)
        self.assertIn("SHARED_CLUSTER_LINK", codes_ab)
        self.assertFalse(fast_ab)

    def test_submission_schemas_valid(self) -> None:
        sub_pred = ROOT / "submission" / "R2_predictions.csv"
        sub_sc = ROOT / "submission" / "R2_size_chart_top5.csv"
        if not sub_pred.exists():
            self.skipTest("Submission not generated yet")
        if str(R2_KIT) not in sys.path:
            sys.path.insert(0, str(R2_KIT))
        from evaluate import load_predictions, load_size_chart
        preds, _ = load_predictions(sub_pred)
        sc = load_size_chart(sub_sc, "size-chart")
        self.assertEqual(len(preds), 16932)
        self.assertEqual(len(sc), 5)


if __name__ == "__main__":
    unittest.main()
