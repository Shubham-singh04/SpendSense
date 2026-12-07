"""Run the whole pipeline on the demo data and write docs/results.md from REAL outputs.

    python scripts/generate_results.py

Never edit docs/results.md by hand: re-run this script instead, so every number in your report is repeatable.
"""
import argparse
import hashlib
import platform
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import plotly               # noqa: E402
import sklearn              # noqa: E402

from src import config as C                                                    # noqa: E402
from src.analytics import calculate_kpis, category_breakdown, monthly_summary  # noqa: E402
from src.anomaly_detection import compare_methods, detect_iqr, detect_isolation_forest  # noqa: E402
from src.categorization import apply_rules, categorize, train_text_classifier  # noqa: E402
from src.data_cleaning import clean_transactions                                # noqa: E402
from src.data_loader import inspect_raw, load_raw_transactions                  # noqa: E402
from src.forecasting import forecast_next_month, monthly_expense_series         # noqa: E402

PLANTED = ["T9001", "T9002", "T9003"]
OUT = ROOT / "docs" / "results.md"


def table(df, floatfmt="{:,.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=C.DEFAULT_USER, help="which demo user's data to analyse")
    user = ap.parse_args().user
    path = C.user_data_path(user)
    if not path.exists():
        sys.exit(f"{path} not found. Run: python scripts/generate_synthetic_data.py")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    raw = load_raw_transactions(path)
    inspection = inspect_raw(raw)
    clean, rejected, report = clean_transactions(raw)
    kpis = calculate_kpis(clean)
    series = monthly_expense_series(clean)
    fc = forecast_next_month(series)
    iqr, iso = detect_iqr(clean), detect_isolation_forest(clean)
    overlap = compare_methods(iqr, iso)
    _, rule_changed = apply_rules(clean)
    model, cat_report = train_text_classifier(clean)

    L = [f"# Results (generated {date.today()} by scripts/generate_results.py)", "",
         "> Every number below was produced by running the code. **The data is SYNTHETIC.** Do not edit by hand.", "",
         "## Run details", f"- Dataset: `{path.relative_to(ROOT).as_posix()}` (user `{user}`, md5 `{md5}`), synthetic, generator seed 42 (+ per-user offset)",
         f"- Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}, "
         f"scikit-learn {sklearn.__version__}, plotly {plotly.__version__}",
         f"- Model random_state: {C.RANDOM_STATE}", "",
         "## Raw data inspection", f"- Shape: {inspection['shape']}", f"- Missing values: {inspection['missing_values']}",
         f"- Duplicate IDs: {inspection['duplicate_ids']}", f"- Unparseable dates: {inspection['unparseable_dates']}",
         f"- Non-numeric amounts: {inspection['non_numeric_amounts']}", f"- Non-positive amounts: {inspection['non_positive_amounts']}", "",
         "## Cleaning report", f"- Rows in: {report['rows_in']}, clean: {report['rows_clean']}, rejected: {report['rows_rejected']}",
         f"- Reject reasons: {report['reject_reasons']}", f"- Missing categories filled with Other: {report['categories_filled']}", "",
         "## Overall KPIs (all clean rows, including the partial last month)"]
    L += [f"- {k}: " + ("N/A" if v is None else f"{v:,.2f}") for k, v in kpis.items()]
    L += ["", "## Category breakdown (net expense)", table(category_breakdown(clean)), "",
          "## Forecasting", f"- Complete months used: {fc['n_months']} (partial month excluded), status: `{fc['status']}`"]
    if fc["evaluation"] is not None:
        ev = fc["evaluation"]
        L += [f"- Walk-forward evaluation: {ev['n_train']} training rows, {ev['n_test']} test months "
              f"(test months: {ev['predictions']['month'].min():%b %Y} to {ev['predictions']['month'].max():%b %Y})", "",
              table(ev["table"], "{:,.0f}"), ""]
        t = ev["table"].set_index("model")["mae"]
        best_base = t[[m for m in t.index if m in ("naive", "moving_average", "seasonal_naive")]].min()
        best_ml = t[[m for m in t.index if m in ("ridge", "random_forest")]].min()
        verdict = "beat" if best_ml < best_base else "did NOT beat"
        L += [f"- Interpretation (computed): best ML MAE {best_ml:,.0f} vs best baseline MAE {best_base:,.0f}, so ML {verdict} "
              f"the best baseline on these {ev['n_test']} test months. With so few test months this ranking is noisy; "
              "planted large purchases in the test period also inflate every model's error.", ""]
    if fc["predicted"] is not None:
        L += [f"- Next month ({fc['next_month']:%b %Y}) estimate: {fc['predicted']:,.0f} using `{fc['method']}` "
              f"(range {fc['low']:,.0f} to {fc['high']:,.0f}, based on MAE {fc['mae']:,.0f})"]
    L += ["- Warnings shown to the user:"] + [f"  - {w}" for w in fc["warnings"]]
    L += ["", "## Unusual-transaction detection",
          f"- IQR (per category, recurring charges excluded): {overlap['n_iqr']} flagged",
          f"- Isolation Forest (contamination {C.ISO_CONTAMINATION}): {overlap['n_isolation_forest']} flagged",
          f"- Flagged by both: {len(overlap['both'])}; IQR only: {len(overlap['iqr_only'])}; Isolation Forest only: {len(overlap['isolation_forest_only'])}",
          f"- Sanity check, planted rows {PLANTED}: IQR caught {len(set(PLANTED) & set(iqr['transaction_id']))}/3, "
          f"Isolation Forest caught {len(set(PLANTED) & set(iso['transaction_id']))}/3",
          "- The 3 planted rows are a sanity check, not a benchmark. Without labels, precision and recall cannot be computed reliably.",
          "", "## Categorisation",
          f"- Keyword rules re-categorised {rule_changed} expense rows currently labelled Other"]
    if model is not None:
        L += [f"- Optional TF-IDF + Logistic Regression: accuracy {cat_report['accuracy']:.3f} on {cat_report['n_test']} held-out "
              "rows. **Misleading:** synthetic descriptions repeat, so this is inflated. Test on hand-written unseen descriptions."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
