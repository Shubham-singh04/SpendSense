import pytest

from src.data_loader import DataLoadError, inspect_raw, load_raw_transactions, schema_example_csv

HEADER = "transaction_id,date,description,category,type,amount\n"


def test_reads_everything_as_text():
    df = load_raw_transactions((HEADER + "T1,2026-01-01,x,Food,expense,0100\n").encode())
    assert df.loc[0, "amount"] == "0100"            # not converted to a number: leading zero kept


def test_column_names_are_normalised():
    df = load_raw_transactions(b" Transaction_ID ,DATE,Description,Category,TYPE,Amount\nT1,2026-01-01,x,Food,expense,5\n")
    assert list(df.columns)[0] == "transaction_id"


def test_empty_and_header_only_and_missing_columns():
    with pytest.raises(DataLoadError, match="empty"):
        load_raw_transactions(b"")
    assert load_raw_transactions(HEADER.encode()).empty
    with pytest.raises(DataLoadError, match="Missing required column"):
        load_raw_transactions(b"date,amount\n2026-01-01,5\n")


def test_size_limit():
    with pytest.raises(DataLoadError, match="larger than"):
        load_raw_transactions(b"x" * 2048, max_mb=0.001)


def test_non_utf8_falls_back():
    data = (HEADER + "T1,2026-01-01,Café Coffee Day,Food,expense,5\n").encode("cp1252")
    assert load_raw_transactions(data).loc[0, "description"] == "Café Coffee Day"


def test_inspect_raw_counts_problems():
    raw = load_raw_transactions((HEADER + "T1,not a date,x,Food,expense,-5\nT1,2026-01-01,x,,expense,\n").encode())
    info = inspect_raw(raw)
    assert info["unparseable_dates"] == 1 and info["duplicate_ids"] == 1 and info["non_positive_amounts"] == 1
    assert info["missing_values"]["category"] == 1 and info["missing_values"]["amount"] == 1


def test_schema_example_is_loadable():
    assert len(load_raw_transactions(schema_example_csv())) == 3
