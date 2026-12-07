"""End to end: raw CSV text -> clean -> KPIs -> monthly summary, with numbers checkable by hand."""
import pytest

from src.analytics import calculate_kpis, category_breakdown, monthly_summary
from src.data_cleaning import clean_transactions
from src.data_loader import load_raw_transactions
from src.forecasting import forecast_next_month, monthly_expense_series

CSV = """transaction_id,date,description,category,type,amount
A1,2026-01-01,Salary,Salary,income,10000
A2,2026-01-05,Swiggy order,Food,expense,400
A3,2026-01-06,Uber ride,Travel,expense,600
A4,2026-01-07,Swiggy refund,Food,refund,100
A5,2026-01-08,Bad row,Food,expense,-5
A5,2026-01-09,Duplicate id,Food,expense,5
A6,2026-02-01,Salary,Salary,income,10000
A7,2026-02-10,Amazon order,Shopping,expense,1500
A8,2026-03-01,Salary,Salary,income,10000
A9,2026-03-12,Restaurant,,expense,500
"""


def test_pipeline_numbers():
    clean, rejected, report = clean_transactions(load_raw_transactions(CSV.encode()))
    assert (report["rows_in"], report["rows_clean"], report["rows_rejected"]) == (10, 9, 1)
    assert report["categories_filled"] == 1 and report["reject_reasons"] == {"non_positive_amount": 1}
    k = calculate_kpis(clean)
    assert k["total_income"] == 30000 and k["net_expense"] == 400 + 600 - 100 + 5 + 1500 + 500
    s = monthly_summary(clean).set_index("month")
    jan = s.iloc[0]
    assert jan["net_expense"] == 905 and jan["savings"] == 10000 - 905
    assert category_breakdown(clean)["pct"].sum() == pytest.approx(100.0)


def test_pipeline_to_forecast_gate():
    clean, _, _ = clean_transactions(load_raw_transactions(CSV.encode()))
    series = monthly_expense_series(clean)               # Mar 2026 ends on the 12th -> partial, excluded
    assert len(series) == 2
    assert forecast_next_month(series)["status"] == "none"
