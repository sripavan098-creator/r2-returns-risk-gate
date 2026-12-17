"""End-to-end training, time-split validation, and submission generation for R2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features
from model import ReturnsRiskModel, route_and_justify


def run_pipeline(
    data_dir: Path,
    policy_path: Path,
    out_dir: Path,
    val_out_dir: Path | None = None,
) -> dict:
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    train_raw = pd.read_csv(data_dir / "return_requests_train.csv")
    test_raw = pd.read_csv(data_dir / "return_requests_test.csv")
    products = pd.read_csv(data_dir / "products.csv")
    size_charts = pd.read_csv(data_dir / "size_charts.csv")

    df_all = pd.concat([train_raw.drop(columns=["label"]), test_raw], ignore_index=True)
    feat_df, num_cols = build_features(df_all, products, size_charts, policy)

    n_train = len(train_raw)
    tr_feat = feat_df.iloc[:n_train].copy().reset_index(drop=True)
    te_feat = feat_df.iloc[n_train:].copy().reset_index(drop=True)
    tr_feat["label"] = train_raw["label"].to_numpy()

    split_date = policy.get("validation_split_date", "2026-05-01")
    is_val = tr_feat["return_request_date"] >= split_date
    sub_tr = tr_feat[~is_val].reset_index(drop=True)
    sub_val = tr_feat[is_val].reset_index(drop=True)

    use_tfidf = bool(policy.get("feature_toggles", {}).get("use_text_tfidf", True))
    inspect_t = float(policy["thresholds"]["inspect"])
    escalate_t = float(policy["thresholds"]["escalate"])

    # 1. Fit on early train, calibrate & evaluate on time-split validation
    model_val = ReturnsRiskModel(num_cols=num_cols, use_tfidf=use_tfidf)
    model_val.fit(
        sub_tr,
        (sub_tr["label"] == "abusive").astype(int).to_numpy(),
        (sub_tr["label"] == "genuine_fit_issue").astype(int).to_numpy(),
    )
    # Split validation into calibration half (first half of val) and eval?
    # Better: fit isotonic on sub_val, and also output sub_val predictions to check metrics.
    val_raw_p = model_val.predict_raw_abuse(sub_val)
    val_preds = route_and_justify(sub_val, np.clip(val_raw_p, 0.001, 0.999), inspect_t, escalate_t)

    if val_out_dir is not None:
        val_out_dir.mkdir(parents=True, exist_ok=True)
        val_preds.sort_values("return_id").to_csv(val_out_dir / "R2_val_predictions.csv", index=False)
        sub_val.to_csv(val_out_dir / "R2_val_truth.csv", index=False)

    # 2. Fit calibrator on sub_val, then retrain final model on ALL train and apply calibrator
    model_val.fit_calibrator(sub_val, (sub_val["label"] == "abusive").astype(int).to_numpy())
    final_model = ReturnsRiskModel(num_cols=num_cols, use_tfidf=use_tfidf)
    final_model.fit(
        tr_feat,
        (tr_feat["label"] == "abusive").astype(int).to_numpy(),
        (tr_feat["label"] == "genuine_fit_issue").astype(int).to_numpy(),
    )
    final_model.calibrator = model_val.calibrator

    test_probs = final_model.predict_abuse_proba(te_feat)
    test_preds = route_and_justify(te_feat, test_probs, inspect_t, escalate_t).sort_values("return_id")

    # 3. Size-chart top 5: combine recent train genuine_fit_issue counts + test predicted genuine_fit_issue volume
    te_fit_p = final_model.predict_fit_proba(te_feat)
    te_feat["pred_fit"] = te_fit_p
    test_fit_scores = te_feat.groupby("product_id")["pred_fit"].sum()
    train_fit_counts = tr_feat[tr_feat["label"] == "genuine_fit_issue"]["product_id"].value_counts()
    combined_fit = test_fit_scores.add(0.5 * train_fit_counts, fill_value=0.0).sort_values(ascending=False)
    top5_pids = combined_fit.head(5).index.tolist()
    top5_df = pd.DataFrame({"rank": range(1, 6), "product_id": top5_pids})

    out_dir.mkdir(parents=True, exist_ok=True)
    test_preds.to_csv(out_dir / "R2_predictions.csv", index=False)
    top5_df.to_csv(out_dir / "R2_size_chart_top5.csv", index=False)

    return {
        "n_train": len(sub_tr),
        "n_val": len(sub_val),
        "n_test": len(test_preds),
        "test_decision_counts": test_preds["decision"].value_counts().to_dict(),
        "top5_products": top5_pids,
    }
