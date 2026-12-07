import numpy as np
import pandas as pd

from src.charts import _short_amount, category_heatmap


def table(values):
    months = pd.date_range("2026-01-01", periods=len(values[0]), freq="MS")
    return pd.DataFrame(values, index=[f"Cat{i}" for i in range(len(values))], columns=months)


def test_short_amounts_are_compact():
    assert [_short_amount(v) for v in (0, 450, 1000, 12345, 48000, 99999, 150000, 1200000)] == \
        ["", "450", "1k", "12.3k", "48k", "100k", "1.5L", "12L"]


def test_empty_table_gives_a_no_data_figure():
    assert category_heatmap(pd.DataFrame()).layout.annotations[0].text == "No data to display"


def test_one_huge_month_does_not_wash_out_the_rest_but_hover_keeps_real_values():
    rows = [[1000, 2000, 3000, 4000, 5000, 6000], [1500, 2500, 3500, 4500, 5500, 90000]]
    on, off = category_heatmap(table(rows), compress_outliers=True).data[0], category_heatmap(table(rows), compress_outliers=False).data[0]
    assert on.zmax < off.zmax == 90000                                   # colours scaled to the typical high month
    assert np.nanmax(np.array(on.z)) == on.zmax                           # the outlier is capped for colour only
    assert np.array(on.customdata).max() == 90000                         # hover still shows the real amount
    assert "or more" in on.colorbar.title.text


def test_no_clipping_when_values_are_evenly_spread():
    rows = [[1000, 2000, 3000, 4000, 5000, 6000]]
    trace = category_heatmap(table(rows)).data[0]
    assert trace.zmax == 6000 and "highest month" in trace.colorbar.title.text


def test_cell_labels_can_be_switched_off_and_zero_cells_are_blank():
    rows = [[0, 2500, 12000, 0, 800, 3000]]
    with_text = category_heatmap(table(rows), show_values=True).data[0]
    assert list(with_text.text[0]) == ["", "2.5k", "12k", "", "800", "3k"]
    assert category_heatmap(table(rows), show_values=False).data[0].text is None
