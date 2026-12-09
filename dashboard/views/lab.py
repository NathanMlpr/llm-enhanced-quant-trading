import time

import common as c
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.title("Laboratoire")
p = c.pal()
cfg = c.config()
s = cfg.strategy

if c.prices() is None:
    c.missing("Prix absents", c.CMD_FETCH)
    st.stop()

avail = not c.scores().empty
st.warning("Choisir les paramètres en regardant le hors échantillon, c'est du surapprentissage. "
           "Seule la grille de calibrage (2019-2022) sert à les fixer.")

LOOKBACKS = [21, 42, 63, 126, 189, 252]
row1 = st.columns(4)
llm_weight = row1[0].slider("Poids du texte", 0.0, 1.0, float(s["llm_weight"]), 0.05, key="lab_w",
                            help="0 = A (momentum seul), 1 = B (texte seul)", disabled=not avail)
k_max = max(20, 2 * int(s["top_k"]))
top_k = row1[1].slider("Nombre d'actions", 3, k_max, min(int(s["top_k"]), k_max), key=f"lab_k_{c.universe()}")
cost = row1[2].slider("Frais (pb par transaction)", 0, 50, int(s["cost_bps"]), key="lab_cost")
lookback = row1[3].select_slider("Momentum (jours de bourse)", LOOKBACKS, value=int(s["momentum_lookback"]),
                                 format_func=lambda d: f"{d} j (~{round(d / 21)} mois)", key="lab_lb")
row2 = st.columns([1.35, 1])
weighting = row2[0].segmented_control("Pondération", ["score", "equal"], default=s["weighting"], required=True,
                                      format_func={"score": "Selon les notes", "equal": "Parts égales"}.get,
                                      key="lab_wt") or s["weighting"]
max_w = row2[1].slider("Plafond par ligne", 0.01, 1.0, float(s["max_weight"]), 0.01, format="%.2f",
                       key=f"lab_cap_{c.universe()}")
if not avail:
    llm_weight = 0.0


@st.cache_data(show_spinner=False, max_entries=256)
def lab_backtest(llm_weight: float, top_k: int, weighting: str, cost: float, lookback: int,
                 max_w: float, mtime_key: tuple, universe_name: str) -> tuple[pd.Series, float]:
    from llmquant.strategy.backtest import StrategySpec, run_backtest

    prices, _ = c.prices()
    sc = c.scores() if llm_weight > 0 else None
    spec = StrategySpec("Réglage", llm_weight, top_k=top_k,
                        weighting=weighting, max_weight=max_w, lookback=lookback, cost_bps=cost)
    t0 = time.perf_counter()
    res = run_backtest(prices, sc, spec, c.config())  # config of universe_name: point-in-time members
    return res.returns, time.perf_counter() - t0


key = (c._mtime(c.PRICES_PATH),) + c._score_mtimes()
with st.spinner("Backtest…"):
    lab, secs = lab_backtest(round(llm_weight, 4), top_k, weighting, float(cost), lookback,
                             round(max_w, 4), key, c.universe())
LAB = "Votre réglage"
M = c.market()
rets = c.returns()
series = {LAB: lab}
if rets is not None:
    for n in (c.A_NAME, M):
        if n in rets:
            series[n] = rets[n].reindex(lab.index)
else:
    prices, bench = c.prices()
    if M in bench:
        series[M] = bench[M].pct_change().reindex(lab.index).fillna(0.0)
frame = pd.DataFrame(series)

fig = go.Figure()
eq = c.equity(frame)
for name in frame.columns:
    stl = {"color": p["ink"], "dash": "solid", "width": 3} if name == LAB else c.series_style(name)
    fig.add_scatter(x=eq.index, y=eq[name], name=name, mode="lines",
                    line=dict(color=stl["color"], dash=stl["dash"], width=stl["width"]), hovertemplate="%{y:.1f}")
c.add_period_marks(fig, eq.index.min(), eq.index.max())
c.layout(fig, height=400, ytitle="Valeur (base 100)", log=True)
c.chart(fig, key="lab_equity")
st.caption(f"Calculé en {c.fr_num(secs, 1)} s · échelle log")

from llmquant.analysis.metrics import compute_metrics

rows = []
for pname, (a, b) in c.periods(frame.index.max()).items():
    sub = frame.loc[a:b]
    for name in frame.columns:
        m = compute_metrics(sub[name], None if name == M or M not in sub else sub[M])
        rows.append({"Période": pname, "Série": name, **m})
mt = pd.DataFrame(rows)
sharpe = mt.pivot(index="Série", columns="Période", values="Sharpe").reindex(columns=list(c.periods(frame.index.max())))
sharpe = sharpe.reindex([n for n in frame.columns])
st.subheader("Sharpe par période")
st.dataframe(sharpe.style.format(lambda v: c.fr_num(v)).apply(
    lambda r: ["font-weight: 700" if r.name == LAB else ""] * len(r), axis=1), width="stretch")
total = mt[mt["Période"] == "Total"].set_index("Série").reindex(frame.columns)
cols = ["CAGR", "Volatilité", "Max drawdown", "Alpha annualisé", "Information ratio"]
st.dataframe(total[[k for k in cols if k in total]].style.format(
    {k: (lambda v: c.fr_num(v)) if k == "Information ratio" else (lambda v: c.fr_pct(v)) for k in cols if k in total}),
    width="stretch")

# ---------------------------------------------------------------- sensitivity grid (calibration only)
st.subheader("Grille de sensibilité · calibrage")
grid = c.read_parquet(c.backtest_dir() / "sensitivity.parquet")
if grid is None or grid.empty:
    c.missing("Grille absente", c.CMD_BACKTEST)
    st.stop()
g = grid.pivot(index="llm_weight", columns="top_k", values="sharpe").sort_index()
fig = go.Figure(go.Heatmap(
    z=g.to_numpy(), x=[str(k) for k in g.columns], y=[c.fr_num(w) for w in g.index],
    colorscale=c.sequential_scale(), colorbar=dict(title="Sharpe"), xgap=2, ygap=2,
    text=[[c.fr_num(v) for v in row] for row in g.to_numpy()], texttemplate="%{text}",
    hovertemplate="Poids du texte %{y} · %{x} actions<br>Sharpe %{text}<extra></extra>",
))
if any(abs(llm_weight - w) < 1e-9 for w in g.index) and top_k in set(g.columns):
    fig.add_scatter(x=[str(top_k)], y=[c.fr_num(llm_weight)], mode="markers", name="Votre réglage",
                    marker=dict(symbol="square-open", size=46, color=p["ink"], line=dict(width=3)),
                    hoverinfo="skip")
c.layout(fig, height=360, legend=False, hover="closest")
fig.update_xaxes(title="Nombre d'actions", type="category")
fig.update_yaxes(title="Poids du texte", type="category")
c.chart(fig, key="lab_grid")
calib = f"{pd.Timestamp(cfg.dates['backtest_start']).year}-{pd.Timestamp(cfg.dates['oos_start']).year - 1}"
st.caption(f"Sharpe annualisé {calib} · notes : {c.llm_label()} · autres paramètres = config.yaml")
