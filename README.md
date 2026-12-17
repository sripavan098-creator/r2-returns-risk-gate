# r2-returns-risk-gate — R2 Returns Fraud vs. Genuine Grievance Sorter

Offline, cost-sensitive, fairness-aware returns risk gate for Saffron Retail Group.

## Architecture
- **Policy Config (`FULL_CODE/config/risk_policy.json`):** Externalizes the cost matrix, Bayes-optimal thresholds (`inspect >= 0.4167`, `escalate >= 0.9694`), category late-return tolerances, text pattern regexes, and fairness proxy toggles.
- **Causal Feature Engineering (`FULL_CODE/src/features.py`):** Computes strictly causal customer history (30d/60d/90d rolling return counts, repeated reason text, repeated size/subcategory/product counts, days since last return) with zero future leakage, plus order/MRP ratios, size-chart metadata, and Hinglish/English text signals.
- **Calibrated Risk & Fit Models (`FULL_CODE/src/model.py`):** `HistGradientBoostingClassifier` + TF-IDF SVD text embeddings + isotonic probability calibration (`ECE = 0.0073`), paired with a `genuine_fit_issue` classifier for size-chart top-5 ranking and human-readable reason codes.

## Quick Start
```bash
# Train, run time-split validation (May-Jun 2026), and generate test submission
python3 FULL_CODE/src/cli.py --data-dir ../R2_Returns_Fraud_vs_Genuine_Grievance/data --out submission --val-out val_eval

# Evaluate held-out time-split validation
python3 ../R2_Returns_Fraud_vs_Genuine_Grievance/evaluate.py --submission val_eval/R2_val_predictions.csv --truth val_eval/R2_val_truth.csv --size_chart submission/R2_size_chart_top5.csv --out score_val.json

# Run unit tests & schema validation
python3 -m unittest discover -s FULL_CODE/tests -v
```

## Benchmark (Baseline vs. Risk Gate)
| Metric | Kit Baseline (Train) | Risk Gate (Held-out Time Split May-Jun 2026) |
|---|---|---|
| Primary Score (excl. hidden size_chart) | 0.0330 | **0.3085** |
| Savings | 0.0212 | **0.1986** |
| Fairness Score | 0.8511 | **0.8532** (non-English vs English = 0.97) |
| Genuine Escalated | 0 | **0** |
| Average Precision | 0.1052 | **0.5953** |
| ECE (10 bins) / Brier | 0.0157 / 0.0704 | **0.0073 / 0.0484** |

## Adapting for On-Site Hackathon Twists
- **New cost matrix or decision thresholds:** Update `cost_matrix` and `thresholds` in `FULL_CODE/config/risk_policy.json`.
- **New category return-window tolerances:** Edit `category_tolerances` in `FULL_CODE/config/risk_policy.json`.
- **New Hinglish/fraud keywords:** Add regex patterns under `text_patterns` in `FULL_CODE/config/risk_policy.json`.
