import common as c
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.title("Vue d'ensemble")

rets = c.returns()
if rets is None:
    c.missing("Résultats du backtest absents", c.CMD_BACKTEST)
    st.stop()

names = c.strategy_names()
A, B, C = names["A"], names["B"], names["C"]
all_series = c.order_series(rets.columns)
M = c.market()
default = [s for s in (A, C, B, c.EW_NAME, *c.config().benchmarks) if s in rets.columns]

period, start, end = c.period_picker("ov_period")
top = st.columns([6, 1], vertical_alignment="bottom")
with top[0]:
    shown = st.multiselect("Séries", all_series, default=default, key=f"ov_series_{c.universe()}")
with top[1]:
    log = st.toggle("Échelle log", value=False, key="ov_log")

sub = rets.loc[start:end, shown] if shown else rets.loc[start:end, []]

# ---------------------------------------------------------------- A vs C tiles
metrics = c.metrics_for(period, start, end)
if C not in rets.columns:
    st.caption(f"Version C absente des résultats : `{c.CMD_BACKTEST}`")
elif A in metrics.index and C in metrics.index:
    mA, mC = metrics.loc[A], metrics.loc[C]
    pts = lambda x: c.fr_num(100 * x, 1, signed=True) + " pts"
    tiles = [
        ("Sharpe", c.fr_num(mC["Sharpe"]), c.fr_num(mC["Sharpe"] - mA["Sharpe"], signed=True), "normal"),
        ("CAGR", c.fr_pct(mC["CAGR"]), pts(mC["CAGR"] - mA["CAGR"]), "normal"),
        ("Volatilité", c.fr_pct(mC["Volatilité"]), pts(mC["Volatilité"] - mA["Volatilité"]), "inverse"),
        ("Max drawdown", c.fr_pct(mC["Max drawdown"]), pts(mC["Max drawdown"] - mA["Max drawdown"]), "normal"),
    ]
    cols = st.columns(len(tiles) + 1)
    cols[0].metric("Comparaison", "C vs A", help=f"{C} comparé à {A}, période : {period}")
    for col, (label, value, delta, dc) in zip(cols[1:], tiles):
        col.metric(f"{label} (C)", value, delta, delta_color=dc, delta_description="vs A")

# ---------------------------------------------------------------- equity curves
if sub.shape[1]:
    eq = c.equity(sub)
    fig = go.Figure()
    for name in sub.columns:
        stl = c.series_style(name)
        fig.add_scatter(x=eq.index, y=eq[name], name=name, mode="lines",
                        line=dict(color=stl["color"], dash=stl["dash"], width=stl["width"]),
                        hovertemplate="%{y:.1f}")
    c.add_period_marks(fig, start, end)
    c.layout(fig, height=440, ytitle="Valeur (base 100)", log=log)
    st.subheader("Valeur du portefeuille")
    c.chart(fig, key="ov_equity")

    dd = c.drawdown(sub)
    fig = go.Figure()
    for name in dd.columns:
        stl = c.series_style(name)
        fig.add_scatter(x=dd.index, y=dd[name], name=name, mode="lines",
                        line=dict(color=stl["color"], dash=stl["dash"], width=1.4),
                        hovertemplate="%{y:.1%}")
    c.layout(fig, height=260, ytitle="Drawdown", yfmt=".0%", legend=False)
    st.subheader("Drawdown")
    c.chart(fig, key="ov_dd")

# ---------------------------------------------------------------- metrics table
st.subheader("Indicateurs")
cols = ["CAGR", "Volatilité", "Sharpe", "Max drawdown", "Alpha annualisé", "Information ratio", "t-stat alpha (NW)"]
pct_cols = {"CAGR", "Volatilité", "Max drawdown", "Alpha annualisé"}
table = metrics.reindex(c.order_series(metrics.index))[[k for k in cols if k in metrics.columns]]
p = c.pal()


def _hl(row: pd.Series):
    color = {A: p["blue"], C: p["orange"]}.get(row.name)
    css = f"background-color: {color}22; font-weight: 600" if color else ""
    return [css] * len(row)


styler = (table.style
          .format({k: (lambda v: c.fr_pct(v)) if k in pct_cols else (lambda v: c.fr_num(v)) for k in table.columns}, na_rep="–")
          .apply(_hl, axis=1))
st.dataframe(styler, width="stretch",
             column_config={"Alpha annualisé": st.column_config.Column(help=f"vs {M}"),
                            "Information ratio": st.column_config.Column(help=f"vs {M}"),
                            "t-stat alpha (NW)": st.column_config.Column(help=f"Newey-West, vs {M}")})
st.caption(f"{c.universe_label()} · {period} · {c.fr_date(start)} → {c.fr_date(min(end, rets.index.max()))} · frais inclus · alpha et IR vs {M}")

# ---------------------------------------------------------------- Sharpe difference test
st.subheader("Test de différence de Sharpe vs A")
tests = c.sharpe_tests_for(period, start, end)
if tests.empty:
    c.missing("Tests absents", c.CMD_BACKTEST)
else:
    tests = tests.set_index("Stratégie").reindex(c.order_series(tests["Stratégie"]))
    if C in tests.index:
        t = tests.loc[C]
        verdict = "significatif" if t["p-value"] < 0.05 else "non significatif"
        st.markdown(f"**C vs A** : ΔSharpe {c.fr_num(t['Différence'], signed=True)} · z = {c.fr_num(t['z'])} · "
                    f"p = {c.fr_num(t['p-value'], 3)} → **{verdict}** à 5 %")
    show = tests[["Sharpe 1", "Sharpe 2", "Différence", "Corrélation", "z", "p-value", "Jours"]].rename(
        columns={"Sharpe 1": "Sharpe stratégie", "Sharpe 2": "Sharpe A"})
    st.dataframe(show.style.format({k: (lambda v: c.fr_num(v, 0)) if k == "Jours" else
                                    (lambda v: c.fr_num(v, 3)) if k == "p-value" else (lambda v: c.fr_num(v))
                                    for k in show.columns}, na_rep="–"),
                 width="stretch",
                 column_config={"p-value": st.column_config.Column(help="Jobson-Korkie-Memmel, bilatéral")})
