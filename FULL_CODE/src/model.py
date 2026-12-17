"""Model training, isotonic calibration, Bayes-optimal routing, and reason-code generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression


class ReturnsRiskModel:
    """Calibrated HistGradientBoosting risk scorer + fit-issue detector."""

    def __init__(self, num_cols: list[str], use_tfidf: bool = True, seed: int = 2026):
        self.num_cols = num_cols
        self.use_tfidf = use_tfidf
        self.seed = seed
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=300, min_df=5)
        self.svd = TruncatedSVD(n_components=24, random_state=seed)
        self.abuse_clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=seed,
        )
        self.fit_clf = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            random_state=seed,
        )
        self.calibrator: IsotonicRegression | None = None

    def _make_X(self, df: pd.DataFrame, fit_text: bool = False) -> np.ndarray:
        X_num = df[self.num_cols].astype(float).to_numpy()
        if not self.use_tfidf:
            return X_num
        texts = df["customer_reason"].fillna("").astype(str)
        if fit_text:
            tf = self.tfidf.fit_transform(texts)
            X_txt = self.svd.fit_transform(tf)
        else:
            tf = self.tfidf.transform(texts)
            X_txt = self.svd.transform(tf)
        return np.hstack([X_num, X_txt])

    def fit(self, df_train: pd.DataFrame, y_abuse: np.ndarray, y_fit: np.ndarray) -> None:
        X = self._make_X(df_train, fit_text=True)
        self.abuse_clf.fit(X, y_abuse)
        self.fit_clf.fit(X, y_fit)

    def fit_calibrator(self, df_val: pd.DataFrame, y_val_abuse: np.ndarray) -> None:
        raw_p = self.predict_raw_abuse(df_val)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_p, y_val_abuse)
        self.calibrator = iso

    def predict_raw_abuse(self, df: pd.DataFrame) -> np.ndarray:
        X = self._make_X(df, fit_text=False)
        return self.abuse_clf.predict_proba(X)[:, 1]

    def predict_abuse_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_abuse(df)
        if self.calibrator is not None:
            return np.clip(self.calibrator.predict(raw), 0.001, 0.999)
        return np.clip(raw, 0.001, 0.999)

    def predict_fit_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._make_X(df, fit_text=False)
        return self.fit_clf.predict_proba(X)[:, 1]


def route_and_justify(
    df: pd.DataFrame,
    probs: np.ndarray,
    inspect_thresh: float,
    escalate_thresh: float,
) -> pd.DataFrame:
    """Apply Bayes-optimal cost thresholds and generate human-readable justifications."""
    decisions = np.where(
        probs >= escalate_thresh,
        "escalate",
        np.where(probs >= inspect_thresh, "inspect", "auto_approve"),
    )

    justifications: list[str] = []
    for p, dec, row in zip(probs, decisions, df.itertuples(index=False)):
        reasons: list[str] = []
        if row.prior_same_text_count >= 1:
            reasons.append(f"repeated reason text ({int(row.prior_same_text_count)} prior)")
        if row.prior_returns_30d >= 2:
            reasons.append(f"{int(row.prior_returns_30d)} returns in last 30d")
        elif row.prior_returns_60d >= 3:
            reasons.append(f"{int(row.prior_returns_60d)} returns in last 60d")
        if row.prior_return_rate_clean >= 0.5 and row.prior_orders_clean >= 3:
            reasons.append(f"high prior return rate ({row.prior_return_rate_clean:.2f} over {int(row.prior_orders_clean)} orders)")
        if row.kw_empty_used > 0:
            reasons.append("empty-box/used-item claim")
        if row.is_late_return > 0:
            reasons.append(f"late return (day {int(row.days_since_delivery)})")

        if dec == "auto_approve":
            genuine_hints: list[str] = []
            if row.kw_fit_size > 0:
                genuine_hints.append("fit/size exchange signal")
            elif row.kw_quality > 0:
                genuine_hints.append("quality/defect signal")
            elif row.kw_wrong_item > 0:
                genuine_hints.append("wrong-item signal")
            if row.prior_returns_60d == 0:
                genuine_hints.append("no recent returns in 60d")
            summary = "; ".join(genuine_hints) if genuine_hints else "low-risk return profile"
            justifications.append(f"Low risk (P={p:.2f}): {summary}")
        else:
            summary = "; ".join(reasons[:3]) if reasons else f"elevated multi-signal risk score (P={p:.2f})"
            prefix = "High risk" if dec == "escalate" else "Moderate-high risk"
            justifications.append(f"{prefix} (P={p:.2f}): {summary}")

    return pd.DataFrame({
        "return_id": df["return_id"].to_numpy(),
        "decision": decisions,
        "confidence": np.round(probs, 4),
        "justification": justifications,
    })
