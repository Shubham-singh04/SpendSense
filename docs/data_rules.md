# Data rules (DRAFT - rewrite in your own words for Task 1.4)

> This draft matches what the code in `src/data_cleaning.py` actually does. Your examiner will expect you to
> explain every rule, so read it, understand it, and rewrite it in your own words.

## Schema
| Column | Type | Meaning |
|---|---|---|
| transaction_id | text | Unique id (e.g. T0001) |
| date | date, YYYY-MM-DD | When it happened |
| description | text | Merchant or note |
| category | text | Food, Travel, Shopping, Bills, Education, Entertainment, Healthcare, Other (expenses/refunds); Salary, Freelance (income) |
| type | text | income, expense or refund (case-insensitive on input) |
| amount | number | Always positive; `type` gives the direction |

## What happens to bad rows
| Problem | Action | Reason code |
|---|---|---|
| Missing transaction_id | Reject | missing_id |
| type not income/expense/refund | Reject | invalid_type |
| Date missing or not a real YYYY-MM-DD date | Reject | invalid_date |
| Amount missing or non-numeric | Reject | invalid_amount |
| Amount zero or negative | Reject | non_positive_amount |
| Repeated transaction_id | Keep first valid row, reject the rest | duplicate_id |
| Missing category | Repair: set to `Other`, counted in the report | - |
| Missing description | Repair: "(no description)", counted | - |
| Extra spaces, mixed case, `1,200` or `₹1200` amounts | Repair (formatting only, no guessing) | - |

Nothing is silently deleted: rejected rows go to a separate table with the original values, the file row number
and the reason, and can be downloaded, fixed and re-uploaded.

## Financial definitions
- **Refund:** reduces expense in the same category and month. It is never counted as income.
- **Net expense** = expenses - refunds. **Net savings** = income - net expense.
- **Savings rate** = net savings / income x 100; shown as N/A when income is 0.
- **Average daily expense** = net expense / calendar days in the selected range (not only days with transactions).
- **Percentage change** is undefined (None) when the previous value is missing or 0.
- **Partial month:** the latest month is partial if the data ends before its last day. It is excluded from forecasting and marked on charts.

## Forecast and anomaly rules
- Under 3 complete months: no forecast. 3-11: baseline only. 12+: ML models are compared with baselines.
- Chronological split (first 75% of feature rows train, rest test); features use only earlier months.
- Unusual transactions: expenses only; per-category IQR fence (Q3 + 1.5 x IQR), categories with <8 rows use the overall fence; repeating fixed charges (same description, 3+ times, amounts within 5%) are not flagged.
- Wording: "unusual" / "needs review", never "fraud".
