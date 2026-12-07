# Results (generated 2026-11-05 by scripts/generate_results.py)

> Every number below was produced by running the code. **The data is SYNTHETIC.** Do not edit by hand.

## Run details
- Dataset: `data/users/arjun/transactions.csv` (user `arjun`, md5 `ed42a78297d4c80f3411c6df1ddda198`), synthetic, generator seed 42 (+ per-user offset)
- Python 3.12.3, pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, plotly 7.1.0
- Model random_state: 42

## Raw data inspection
- Shape: (1050, 6)
- Missing values: {'transaction_id': 0, 'date': 0, 'description': 0, 'category': 1, 'type': 0, 'amount': 1}
- Duplicate IDs: 1
- Unparseable dates: 1
- Non-numeric amounts: 0
- Non-positive amounts: 1

## Cleaning report
- Rows in: 1050, clean: 1046, rejected: 4
- Reject reasons: {'non_positive_amount': 1, 'duplicate_id': 1, 'invalid_date': 1, 'invalid_amount': 1}
- Missing categories filled with Other: 1

## Overall KPIs (all clean rows, including the partial last month)
- total_income: 1,754,000.00
- total_expense: 1,225,152.79
- total_refunds: 17,189.04
- net_expense: 1,207,963.75
- net_savings: 546,036.25
- savings_rate: 31.13

## Category breakdown (net expense)
| category | net_expense | pct |
|---|---|---|
| Bills | 445,542.87 | 36.88 |
| Travel | 206,208.80 | 17.07 |
| Food | 202,514.80 | 16.76 |
| Shopping | 199,712.03 | 16.53 |
| Other | 55,666.58 | 4.61 |
| Healthcare | 48,973.30 | 4.05 |
| Entertainment | 37,183.86 | 3.08 |
| Education | 12,161.51 | 1.01 |

## Forecasting
- Complete months used: 24 (partial month excluded), status: `ml_ok`
- Walk-forward evaluation: 15 training rows, 6 test months (test months: May 2026 to Oct 2026)

| model | mae | rmse |
|---|---|---|
| random_forest | 10,153 | 10,648 |
| seasonal_naive | 11,955 | 13,093 |
| ridge | 12,314 | 16,112 |
| moving_average | 14,787 | 18,417 |
| naive | 22,180 | 24,044 |

- Interpretation (computed): best ML MAE 10,153 vs best baseline MAE 11,955, so ML beat the best baseline on these 6 test months. With so few test months this ranking is noisy; planted large purchases in the test period also inflate every model's error.

- Next month (Nov 2026) estimate: 60,001 using `random_forest` (range 49,848 to 70,154, based on MAE 10,153)
- Warnings shown to the user:
  - Model ranking rests on only 6 test months and is noisy.
  - The range is the model's average past error (MAE), not a statistical confidence interval.

## Unusual-transaction detection
- IQR (per category, recurring charges excluded): 61 flagged
- Isolation Forest (contamination 0.02): 18 flagged
- Flagged by both: 10; IQR only: 51; Isolation Forest only: 8
- Sanity check, planted rows ['T9001', 'T9002', 'T9003']: IQR caught 3/3, Isolation Forest caught 3/3
- The 3 planted rows are a sanity check, not a benchmark. Without labels, precision and recall cannot be computed reliably.

## Categorisation
- Keyword rules re-categorised 12 expense rows currently labelled Other
- Optional TF-IDF + Logistic Regression: accuracy 0.975 on 236 held-out rows. **Misleading:** synthetic descriptions repeat, so this is inflated. Test on hand-written unseen descriptions.
