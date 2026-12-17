"""Causal feature engineering for R2 Returns Fraud vs. Genuine Grievance Sorter."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd


def normalise_text_key(text: str) -> str:
    s = re.sub(r"[^a-z ]", " ", str(text).lower())
    return " ".join(w for w in s.split() if len(w) > 2)[:60]


def _size_to_index(size: str) -> float:
    s = str(size).strip().upper()
    alpha = {"XS": 1, "S": 2, "M": 3, "L": 4, "XL": 5, "XXL": 6, "FREE SIZE": 0}
    if s in alpha:
        return float(alpha[s])
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else -1.0


def build_features(
    df_all: pd.DataFrame,
    products: pd.DataFrame,
    size_charts: pd.DataFrame,
    policy: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal features (no future return leakage) for all rows."""
    df = df_all.copy()
    df["customer_reason"] = df["customer_reason"].fillna("")
    df["req_dt"] = pd.to_datetime(df["return_request_date"])
    df["ord_dt"] = pd.to_datetime(df["order_date"])

    # Join product metadata
    prod_cols = ["product_id", "price_inr", "size_chart_id", "fabric", "fit_type", "gender", "available_sizes"]
    df = df.merge(products[prod_cols], on="product_id", how="left")

    # Size chart summary per size_chart_id
    sc_counts = size_charts.groupby("size_chart_id")["size"].nunique().rename("sc_num_sizes")
    df = df.merge(sc_counts, on="size_chart_id", how="left")
    df["has_size_chart"] = df["size_chart_id"].notna() & (df["size_chart_id"].astype(str) != "")
    df["sc_num_sizes"] = df["sc_num_sizes"].fillna(0).astype(float)

    # Exact size-chart row join
    sc_dedup = size_charts.drop_duplicates(["size_chart_id", "size"])
    df = df.merge(
        sc_dedup[["size_chart_id", "size", "chest_cm", "waist_cm", "foot_length_cm"]],
        left_on=["size_chart_id", "size_ordered"],
        right_on=["size_chart_id", "size"],
        how="left",
    )

    # Causal customer history (strictly <= current return_request_date, tie-broken by return_id)
    df["text_key"] = df["customer_reason"].map(normalise_text_key)
    df["_orig_idx"] = np.arange(len(df))
    df = df.sort_values(["customer_id", "req_dt", "return_id"]).reset_index(drop=True)

    n = len(df)
    prior_30d = np.zeros(n, dtype=float)
    prior_60d = np.zeros(n, dtype=float)
    prior_90d = np.zeros(n, dtype=float)
    prior_total_seen = np.zeros(n, dtype=float)
    days_since_last = np.full(n, 999.0, dtype=float)
    prior_same_text = np.zeros(n, dtype=float)
    prior_same_size = np.zeros(n, dtype=float)
    prior_same_subcat = np.zeros(n, dtype=float)
    prior_same_prod = np.zeros(n, dtype=float)

    if policy.get("feature_toggles", {}).get("use_causal_history", True):
        cust_ids = df["customer_id"].to_numpy()
        req_days = (df["req_dt"].astype("int64") // 86_400_000_000_000).to_numpy()
        text_keys = df["text_key"].to_numpy()
        sizes = df["size_ordered"].to_numpy()
        subcats = df["sub_category"].to_numpy()
        prods = df["product_id"].to_numpy()

        prev_cust = None
        q30: deque[int] = deque()
        q60: deque[int] = deque()
        q90: deque[int] = deque()
        last_day: int | None = None
        cnt_total = 0
        cnt_text: dict[str, int] = defaultdict(int)
        cnt_size: dict[str, int] = defaultdict(int)
        cnt_subcat: dict[str, int] = defaultdict(int)
        cnt_prod: dict[str, int] = defaultdict(int)

        for i in range(n):
            c = cust_ids[i]
            d = int(req_days[i])
            if c != prev_cust:
                prev_cust = c
                q30.clear()
                q60.clear()
                q90.clear()
                last_day = None
                cnt_total = 0
                cnt_text.clear()
                cnt_size.clear()
                cnt_subcat.clear()
                cnt_prod.clear()

            while q30 and d - q30[0] > 30:
                q30.popleft()
            while q60 and d - q60[0] > 60:
                q60.popleft()
            while q90 and d - q90[0] > 90:
                q90.popleft()

            prior_30d[i] = len(q30)
            prior_60d[i] = len(q60)
            prior_90d[i] = len(q90)
            prior_total_seen[i] = cnt_total
            days_since_last[i] = float(d - last_day) if last_day is not None else 999.0

            tk = text_keys[i]
            prior_same_text[i] = cnt_text[tk] if len(tk) >= 10 else 0.0
            prior_same_size[i] = cnt_size[sizes[i]]
            prior_same_subcat[i] = cnt_subcat[subcats[i]]
            prior_same_prod[i] = cnt_prod[prods[i]]

            # Update state AFTER recording causal features
            q30.append(d)
            q60.append(d)
            q90.append(d)
            last_day = d
            cnt_total += 1
            if len(tk) >= 10:
                cnt_text[tk] += 1
            cnt_size[sizes[i]] += 1
            cnt_subcat[subcats[i]] += 1
            cnt_prod[prods[i]] += 1

    df["prior_returns_30d"] = prior_30d
    df["prior_returns_60d"] = prior_60d
    df["prior_returns_90d"] = prior_90d
    df["prior_returns_seen"] = prior_total_seen
    df["days_since_last_return"] = days_since_last
    df["prior_same_text_count"] = prior_same_text
    df["prior_same_size_count"] = prior_same_size
    df["prior_same_subcat_count"] = prior_same_subcat
    df["prior_same_prod_count"] = prior_same_prod

    # Order & monetary ratios
    df["prior_return_rate_clean"] = pd.to_numeric(df["prior_return_rate"], errors="coerce").fillna(0.0)
    df["prior_orders_clean"] = pd.to_numeric(df["prior_orders_count"], errors="coerce").fillna(0.0)
    df["estimated_prior_returns"] = df["prior_orders_clean"] * df["prior_return_rate_clean"]
    df["item_share_of_order"] = df["item_price_inr"] / df["order_value_inr"].clip(lower=1.0)
    df["price_to_mrp"] = df["item_price_inr"] / df["price_inr"].fillna(df["item_price_inr"]).clip(lower=1.0)
    df["is_cod"] = (df["payment_method"] == "COD").astype(float)
    df["size_idx"] = df["size_ordered"].map(_size_to_index)
    df["ord_dow"] = df["ord_dt"].dt.dayofweek.astype(float)
    df["req_dow"] = df["req_dt"].dt.dayofweek.astype(float)

    # Category late-return tolerance
    cat_tol = policy.get("category_tolerances", {})
    late_thresh = df["category"].map(lambda c: cat_tol.get(c, {}).get("late_return_days", 24)).astype(float)
    df["is_late_return"] = (df["days_since_delivery"] >= late_thresh).astype(float)
    df["days_to_deadline"] = (30.0 - df["days_since_delivery"]).clip(lower=0.0)

    # Text pattern signals
    low_reason = df["customer_reason"].str.lower()
    patterns = policy.get("text_patterns", {})
    df["kw_empty_used"] = low_reason.str.contains(patterns.get("empty_used", "empty"), regex=True).astype(float)
    df["kw_fit_size"] = low_reason.str.contains(patterns.get("fit_size", "size"), regex=True).astype(float)
    df["kw_quality"] = low_reason.str.contains(patterns.get("quality_defect", "defect"), regex=True).astype(float)
    df["kw_wrong_item"] = low_reason.str.contains(patterns.get("wrong_item", "wrong"), regex=True).astype(float)
    df["reason_len"] = df["customer_reason"].str.len().astype(float)
    df["reason_words"] = df["customer_reason"].str.split().str.len().astype(float)

    # Frequency-encode high-cardinality categoricals without using protected proxies
    for col in ("category", "sub_category", "payment_method", "fulfilment_centre", "fit_type", "fabric"):
        vc = df[col].fillna("UNK").value_counts(normalize=True)
        df[f"{col}_freq"] = df[col].fillna("UNK").map(vc).fillna(0.0).astype(float)

    # Restore original row order
    df = df.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

    num_cols = [
        "delivery_days", "days_since_delivery", "days_to_deadline", "is_late_return",
        "order_value_inr", "item_price_inr", "discount_pct", "items_in_order",
        "item_share_of_order", "price_to_mrp", "is_cod", "size_idx",
        "prior_orders_clean", "prior_return_rate_clean", "estimated_prior_returns",
        "prior_returns_30d", "prior_returns_60d", "prior_returns_90d", "prior_returns_seen",
        "days_since_last_return", "prior_same_text_count", "prior_same_size_count",
        "prior_same_subcat_count", "prior_same_prod_count",
        "has_size_chart", "sc_num_sizes", "chest_cm", "waist_cm", "foot_length_cm",
        "ord_dow", "req_dow",
        "kw_empty_used", "kw_fit_size", "kw_quality", "kw_wrong_item",
        "reason_len", "reason_words",
        "category_freq", "sub_category_freq", "payment_method_freq",
        "fulfilment_centre_freq", "fit_type_freq", "fabric_freq",
    ]
    # Note: customer_tenure_days is intentionally excluded if exclude_protected_proxies is true
    if not policy.get("feature_toggles", {}).get("exclude_protected_proxies", True):
        num_cols.append("customer_tenure_days")

    return df, num_cols
