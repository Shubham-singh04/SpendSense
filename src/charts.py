"""Plotly figure builders. Each function takes a DataFrame and returns a figure; none touches Streamlit."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import config as C
from src.formatting import format_inr


def _legend_rows(fig):
    """How many legend lines the figure will need (0 when the legend is hidden)."""
    if fig.layout.showlegend is False:
        return 0
    named = [t for t in fig.data if getattr(t, "showlegend", None) is not False and getattr(t, "name", None)]
    if len(named) < 2 and not any(t.type == "pie" for t in fig.data):
        return 0
    return 2 if len(named) >= 5 else 1


def apply_theme(fig, title=None, height=360):
    """One place that sets font, background, grid, margins and colourway for every chart.

    The title sits at the very top of the figure and the legend directly above the plot area, with
    enough top margin for both, so they never overlap (legend wraps to a second row when crowded).
    """
    rows = _legend_rows(fig)
    top = (44 if title else 16) + 30 * rows
    fig.update_layout(
        template="plotly_dark", height=height + (30 * rows if title else 0), colorway=C.COLOR_SEQUENCE,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI Variable Text, Segoe UI, SF Pro Text, Inter, system-ui, sans-serif", color=C.COLOR_TEXT, size=13),
        margin=dict(l=10, r=10, t=top, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=C.COLOR_RAISED, font_color=C.COLOR_TEXT, bordercolor=C.COLOR_PRIMARY),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.98, yanchor="top",
                                     font=dict(size=16)))
    fig.update_xaxes(gridcolor="rgba(147,169,173,0.14)", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="rgba(147,169,173,0.14)", zeroline=False, automargin=True)
    return fig


def empty_figure(message="No data to display", height=320):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=15, color=C.COLOR_MUTED))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_theme(fig, height=height)


def _empty(df):
    return df is None or len(df) == 0


def monthly_trend_chart(summary, budget=None, partial_month=None):
    """Net expense per month as a line; optional budget line; optional partial month shown hollow."""
    if _empty(summary):
        return empty_figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary["month"], y=summary["net_expense"], mode="lines+markers",
                             name="Net expense", line=dict(color=C.COLOR_PRIMARY, width=3),
                             hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra></extra>"))
    if partial_month is not None:
        row = summary[summary["month"] == pd.Timestamp(partial_month)]
        if not row.empty:
            fig.add_trace(go.Scatter(x=row["month"], y=row["net_expense"], mode="markers",
                                     name="Partial month", marker=dict(size=12, color="rgba(0,0,0,0)",
                                                                      line=dict(color=C.COLOR_AMBER, width=2))))
    if budget:
        fig.add_hline(y=budget, line_dash="dash", line_color=C.COLOR_AMBER,
                      annotation_text=f"Budget {format_inr(budget)}", annotation_position="top left")
    fig.update_yaxes(title="₹ per month", tickformat=",.0f")
    return apply_theme(fig, "Monthly net expense")


def category_donut_chart(breakdown):
    if _empty(breakdown):
        return empty_figure("No expenses in this selection")
    fig = go.Figure(go.Pie(labels=breakdown["category"], values=breakdown["net_expense"], hole=0.6,
                           sort=False, textinfo="percent",
                           marker=dict(colors=[C.CATEGORY_COLORS.get(c, C.COLOR_MUTED) for c in breakdown["category"]],
                                       line=dict(color=C.COLOR_BG, width=2)),
                           hovertemplate="%{label}<br>₹%{value:,.0f} (%{percent})<extra></extra>"))
    apply_theme(fig, "Spending by category")
    fig.update_layout(showlegend=True, margin=dict(l=10, r=120, t=50, b=10),
                      legend=dict(orientation="v", xanchor="left", x=1.02, yanchor="middle", y=0.5))
    return fig


def income_vs_expense_chart(summary):
    if _empty(summary):
        return empty_figure()
    fig = go.Figure()
    fig.add_bar(x=summary["month"], y=summary["income"], name="Income", marker_color=C.COLOR_TEAL)
    fig.add_bar(x=summary["month"], y=summary["net_expense"], name="Net expense", marker_color=C.COLOR_ROSE)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="₹", tickformat=",.0f")
    return apply_theme(fig, "Income vs net expense")


def savings_trend_chart(summary, use_rate=False):
    if _empty(summary):
        return empty_figure()
    y, name = ("savings_rate", "Savings rate (%)") if use_rate else ("savings", "Net savings (₹)")
    fig = go.Figure(go.Scatter(x=summary["month"], y=summary[y], mode="lines+markers", name=name,
                               line=dict(color=C.COLOR_TEAL, width=3), fill="tozeroy",
                               fillcolor="rgba(46,196,160,0.14)"))
    fig.update_yaxes(title=name, tickformat=",.0f")
    return apply_theme(fig, "Savings rate trend" if use_rate else "Net savings trend")


def weekday_chart(weekday_df):
    if _empty(weekday_df) or weekday_df["total"].sum() == 0:
        return empty_figure("No expense transactions")
    fig = go.Figure(go.Bar(x=weekday_df["weekday"], y=weekday_df["total"], marker_color=C.COLOR_PRIMARY,
                           hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title="Total expense (₹)", tickformat=",.0f")
    return apply_theme(fig, "Spending by weekday")


def top_transactions_chart(top_df):
    if _empty(top_df):
        return empty_figure("No expense transactions")
    d = top_df.iloc[::-1]
    labels = d["description"] + "  (" + pd.to_datetime(d["date"]).dt.strftime("%d %b %Y") + ")"
    fig = go.Figure(go.Bar(x=d["amount"], y=labels, orientation="h", marker_color=C.COLOR_PRIMARY,
                           customdata=d["category"], hovertemplate="%{y}<br>₹%{x:,.0f}<br>%{customdata}<extra></extra>"))
    fig.update_xaxes(title="₹", tickformat=",.0f")
    return apply_theme(fig, "Largest expenses", height=max(320, 34 * len(d) + 90))


def category_bar_chart(breakdown):
    if _empty(breakdown):
        return empty_figure("No expenses in this selection")
    d = breakdown.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["net_expense"], y=d["category"], orientation="h",
                           marker_color=[C.CATEGORY_COLORS.get(c, C.COLOR_MUTED) for c in d["category"]],
                           text=d["pct"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                           hovertemplate="%{y}<br>₹%{x:,.0f}<extra></extra>"))
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(title="Net expense (₹)", tickformat=",.0f", range=[0, float(d["net_expense"].max()) * 1.18])
    return apply_theme(fig, "Net expense by category")


HEATMAP_SCALE = [[0.00, "#0B2A30"], [0.05, "#113C46"], [0.25, "#1B7F86"], [0.50, "#2EC4A0"],
                 [0.72, "#B6D957"], [0.88, "#F6A21E"], [1.00, "#FF6B5E"]]


def _short_amount(v):
    """12345 -> '12k', 150000 -> '1.5L' (compact labels that fit inside heatmap cells)."""
    if v <= 0:
        return ""
    if v < 1000:
        return f"{v:.0f}"
    if v < 100000:
        return f"{v / 1000:.1f}".rstrip("0").rstrip(".") + "k"
    return f"{v / 100000:.1f}".rstrip("0").rstrip(".") + "L"


def category_heatmap(table, show_values=True, compress_outliers=True):
    """Category x month heat table with clearly separated colour bands.

    compress_outliers: colours are scaled to the 95th percentile of non-zero cells, so one huge month does not
    wash out every other cell. Hover and cell labels always show the REAL amounts.
    """
    if _empty(table):
        return empty_figure()
    z = table.to_numpy(dtype=float)
    nonzero = z[z > 0]
    zmax = float(z.max()) if z.size else 1.0
    clipped = False
    if compress_outliers and nonzero.size >= 5:
        cap = float(np.percentile(nonzero, 95))
        if 0 < cap < zmax * 0.85:
            zmax, clipped = cap, True
    labels = [pd.Timestamp(c).strftime("%b %y") for c in table.columns]
    colorbar_title = f"₹ (top colour = ₹{_short_amount(zmax)} or more)" if clipped else "₹ (top colour = highest month)"
    fig = go.Figure(go.Heatmap(
        z=np.minimum(z, zmax), x=labels, y=list(table.index), customdata=z, zmin=0, zmax=zmax,
        colorscale=HEATMAP_SCALE, xgap=2, ygap=2,
        text=[[_short_amount(v) for v in row] for row in z] if show_values else None,
        texttemplate="%{text}" if show_values else None, textfont=dict(size=10),
        hovertemplate="<b>%{y}</b>, %{x}<br>Net expense: ₹%{customdata:,.0f}<extra></extra>",
        colorbar=dict(title=dict(text=colorbar_title, side="right"), tickformat=",.0f", thickness=14)))
    fig.update_xaxes(tickangle=-45, showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return apply_theme(fig, "Category by month (net expense)", height=max(340, 46 * len(table) + 130))


def rolling_chart(summary_with_rolling, window=3):
    if _empty(summary_with_rolling):
        return empty_figure()
    col = f"rolling_{window}m"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary_with_rolling["month"], y=summary_with_rolling["net_expense"],
                             mode="lines+markers", name="Net expense", line=dict(color=C.COLOR_PRIMARY)))
    fig.add_trace(go.Scatter(x=summary_with_rolling["month"], y=summary_with_rolling[col], mode="lines",
                             name=f"{window}-month average", line=dict(color=C.COLOR_SKY, dash="dash")))
    fig.update_yaxes(tickformat=",.0f")
    return apply_theme(fig, "Net expense with rolling average")


def forecast_chart(predictions, next_month=None, next_value=None):
    """Actual vs predicted for the test months, with an optional next-month point."""
    if _empty(predictions):
        return empty_figure("Not enough history to compare models")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=predictions["month"], y=predictions["actual"], name="Actual", mode="lines+markers",
                             line=dict(color=C.COLOR_TEXT, width=3)))
    palette = {"naive": C.COLOR_MUTED, "moving_average": C.COLOR_SKY, "seasonal_naive": C.COLOR_ROSE,
               "ridge": C.COLOR_TEAL, "random_forest": C.COLOR_PRIMARY}
    for col in predictions.columns:
        if col in ("month", "actual"):
            continue
        fig.add_trace(go.Scatter(x=predictions["month"], y=predictions[col], name=col.replace("_", " ").title(),
                                 mode="lines+markers", line=dict(color=palette.get(col), dash="dot")))
    if next_month is not None and next_value is not None:
        fig.add_trace(go.Scatter(x=[next_month], y=[next_value], name="Next-month estimate", mode="markers",
                                 marker=dict(size=14, symbol="diamond", color=C.COLOR_AMBER)))
    fig.update_yaxes(title="₹", tickformat=",.0f")
    return apply_theme(fig, "Actual vs predicted (test months)", height=400)


# ----------------------------------------------------------------------------- Invest Explorer charts
def price_chart(prices_ma, title="Price", sample=False):
    """Closing price with 50- and 200-day moving averages. `sample` marks synthetic data in the title."""
    if _empty(prices_ma):
        return empty_figure("No price data")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices_ma["date"], y=prices_ma["close"], name="Close", mode="lines",
                             line=dict(color=C.COLOR_PRIMARY, width=2.2)))
    fig.add_trace(go.Scatter(x=prices_ma["date"], y=prices_ma["sma50"], name="50-day average", mode="lines",
                             line=dict(color=C.COLOR_SKY, width=1.4, dash="dot")))
    fig.add_trace(go.Scatter(x=prices_ma["date"], y=prices_ma["sma200"], name="200-day average", mode="lines",
                             line=dict(color=C.COLOR_LILAC, width=1.4, dash="dash")))
    fig.update_yaxes(title="Level (sample)" if sample else "Price", tickformat=",.1f")
    return apply_theme(fig, f"{title} (SAMPLE, synthetic data)" if sample else title, height=400)


def drawdown_chart(drawdown, sample=False):
    """Percentage below the highest price so far."""
    if drawdown is None or len(drawdown) == 0:
        return empty_figure("No price data")
    fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown.values, mode="lines", fill="tozeroy",
                               line=dict(color=C.COLOR_ROSE, width=1.5), fillcolor="rgba(255,107,94,0.16)",
                               hovertemplate="%{x|%d %b %Y}<br>%{y:.1f}%<extra></extra>"))
    fig.update_yaxes(title="% below previous high", ticksuffix="%")
    return apply_theme(fig, "Drop from the previous high" + (" (SAMPLE)" if sample else ""), height=300)


def growth_chart(growth_df):
    """What-if balances for each assumed return, against the money paid in."""
    if _empty(growth_df):
        return empty_figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=growth_df["year"], y=growth_df["invested"], name="Money you put in", mode="lines",
                             line=dict(color=C.COLOR_MUTED, width=2, dash="dot")))
    for col, color in zip([c for c in growth_df.columns if c not in ("year", "invested")], [C.COLOR_SKY, C.COLOR_PRIMARY, C.COLOR_TEAL]):
        fig.add_trace(go.Scatter(x=growth_df["year"], y=growth_df[col], name=col, mode="lines+markers", line=dict(color=color, width=2.5)))
    fig.update_xaxes(title="Years")
    fig.update_yaxes(title="₹", tickformat=",.0f")
    return apply_theme(fig, "What-if growth (assumptions, not forecasts)", height=400)
