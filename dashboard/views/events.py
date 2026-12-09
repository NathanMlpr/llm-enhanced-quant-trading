import common as c
import plotly.graph_objects as go
import streamlit as st

st.title("Étude d'événement")
p = c.pal()

es = c.read_parquet(c.backtest_dir() / "event_study.parquet")
if es is None or es.empty:
    c.missing("Étude d'événement absente", c.CMD_BACKTEST)
    st.stop()

QLABEL = {1: "Q1 (notes les plus basses)", 2: "Q2", 3: "Q3", 4: "Q4", 5: "Q5 (notes les plus hautes)"}
qcol = c.quintile_colors()
ctrl = st.columns([4, 1], vertical_alignment="bottom")
horizon_max = int(es["day"].max())
horizon = ctrl[0].slider("Horizon (jours de bourse)", 1, horizon_max, horizon_max, key="ev_h")
band = ctrl[1].toggle("± 1 erreur type", value=False, key="ev_band")

fig = go.Figure()
for q, d in es.groupby("quantile"):
    d = d.sort_values("day")
    color = qcol.get(int(q), p["muted"])
    if band:
        fig.add_scatter(x=list(d["day"]) + list(d["day"][::-1]),
                        y=list(d["mean_car"] + d["sem"]) + list((d["mean_car"] - d["sem"])[::-1]),
                        fill="toself", fillcolor=color, opacity=0.15, line=dict(width=0),
                        hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=d["day"], y=d["mean_car"], mode="lines", name=QLABEL.get(int(q), f"Q{q}"),
                    line=dict(color=color, width=2.4 if q in (1, 5) else 1.6, dash="dot" if q in (2, 4) else "solid"),
                    customdata=d["n"], hovertemplate="%{y:.2%} (n = %{customdata})")
fig.add_vline(x=horizon, line=dict(color=p["muted"], width=1, dash="dot"))
fig.add_hline(y=0, line=dict(color=p["muted"], width=1))
c.layout(fig, height=440, ytitle=f"Rendement anormal cumulé moyen (vs {c.market()})", yfmt=".1%")
fig.update_xaxes(title="Jours de bourse après le communiqué", hoverformat="d")
st.subheader(f"Rendement anormal cumulé par quintile de note · {c.llm_label()}")
c.chart(fig, key="ev_lines")

at = es[es["day"] == horizon].sort_values("quantile")
left, right = st.columns([3, 2])
with left:
    fig = go.Figure(go.Bar(
        x=[QLABEL[int(q)].split(" ")[0] for q in at["quantile"]], y=at["mean_car"],
        marker=dict(color=[qcol[int(q)] for q in at["quantile"]], cornerradius=4),
        error_y=dict(type="data", array=1.96 * at["sem"], color=p["muted"], thickness=1.2),
        customdata=at[["n", "sem"]].to_numpy(),
        hovertemplate="%{x}<br>CAR %{y:.2%} ± %{customdata[1]:.2%}<br>n = %{customdata[0]}<extra></extra>",
    ))
    c.layout(fig, height=320, ytitle=f"CAR à J+{horizon}", yfmt=".1%", legend=False, hover="closest")
    st.caption(f"CAR moyen à J+{horizon}, intervalle à 95 %")
    c.chart(fig, key="ev_bar")
with right:
    q1, q5 = at.set_index("quantile").loc[1], at.set_index("quantile").loc[5]
    spread = q5["mean_car"] - q1["mean_car"]
    se = (q5["sem"] ** 2 + q1["sem"] ** 2) ** 0.5
    st.metric(f"Écart Q5 − Q1 à J+{horizon}", c.fr_pct(spread, 2), help="rendement anormal cumulé moyen")
    st.metric("t-stat de l'écart", c.fr_num(spread / se if se > 0 else float("nan")),
              help="erreurs types des deux quintiles supposées indépendantes")
    st.metric("Communiqués", int(at["n"].sum()), help="fenêtre complète de jours disponible")
