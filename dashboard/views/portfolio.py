import common as c
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.title("Portefeuille actuel")
p = c.pal()

df, meta = c.latest_weights()
if df is None:
    c.missing("Poids du jour absents", f"uv run python main.py --universe {c.universe()}")
else:
    strategy = meta.get("strategy", "")
    color = c.series_style(strategy)["color"] if strategy[:1] in "ABC" else p["orange"]
    facts = {
        "Rééquilibrage": c.fr_date(meta.get("rebalance_date", df["rebalance_date"].iloc[0])),
        "Cours au": c.fr_date(meta.get("asof", df["date"].iloc[0])),
        "Stratégie": f"{strategy or '–'} (poids du texte {c.fr_num(meta.get('llm_weight', float('nan')), 1)})",
        "Notes": meta.get("model", "–"),
        "Positions": meta.get("n_positions", int((df["weight"] > 0).sum())),
    }
    st.markdown(" · ".join(f"{k} **{v}**" for k, v in facts.items()))

    held = df[df["weight"] > 0].sort_values("weight").tail(25)
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(go.Bar(
            x=held["weight"], y=held["ticker"], orientation="h", marker=dict(color=color, cornerradius=4),
            customdata=held[["momentum", "text_score", "composite"]].to_numpy(),
            text=[c.fr_pct(w) for w in held["weight"]], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Poids %{x:.1%}<br>Momentum 3 mois %{customdata[0]:.1%}"
                          "<br>Note texte %{customdata[1]:.2f}<br>Composite %{customdata[2]:.2f}<extra></extra>",
        ))
        c.layout(fig, height=60 + 32 * len(held), yfmt=None, legend=False, hover="closest")
        wmax = held["weight"].max()
        fig.update_xaxes(tickformat=".1%" if wmax < 0.08 else ".0%", title="Poids", range=[0, wmax * 1.25])
        st.subheader("Poids" if (df["weight"] > 0).sum() <= 25 else "Poids · 25 premières lignes")
        c.chart(fig, key="pf_bar")
    with right:
        sel = df["weight"] > 0
        fig = go.Figure()
        for flag, name, mcolor, size in ((False, "Non retenue", p["muted"], 9), (True, "En portefeuille", color, 12)):
            d = df[sel == flag]
            labels = d["ticker"].where(d["rank"] <= 12, "") if flag else d["ticker"]
            fig.add_scatter(x=d["momentum"], y=d["text_score"], mode="markers+text" if flag else "markers",
                            name=name, text=labels,
                            textposition="top center", textfont=dict(size=10, color=p["ink2"]),
                            marker=dict(color=mcolor, size=size, line=dict(color=p["ink"], width=0.5)),
                            customdata=d[["composite", "rank"]].to_numpy(),
                            hovertext=d["ticker"],
                            hovertemplate="<b>%{hovertext}</b><br>Momentum %{x:.1%}<br>Note texte %{y:.2f}"
                                          "<br>Composite %{customdata[0]:.2f} · rang %{customdata[1]}<extra></extra>")
        c.layout(fig, height=60 + 32 * len(held), hover="closest")
        fig.update_xaxes(title="Momentum 3 mois", tickformat=".0%", showgrid=True, gridcolor=p["grid"])
        fig.update_yaxes(title="Note texte")
        st.subheader("Momentum × note du communiqué")
        c.chart(fig, key="pf_scatter")

    table = df.sort_values("rank")[["rank", "ticker", "weight", "momentum", "text_score", "composite"]].copy()
    table[["weight", "momentum"]] *= 100
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("Rang", format="%d"),
            "ticker": "Action",
            "weight": st.column_config.ProgressColumn("Poids", format="%.1f %%", min_value=0, max_value=20),
            "momentum": st.column_config.NumberColumn("Momentum 3 mois", format="%.1f %%"),
            "text_score": st.column_config.NumberColumn("Note texte [-1, 1]", format="%.2f",
                                                        help="dernière note du communiqué, ≤ 120 jours"),
            "composite": st.column_config.NumberColumn("Composite [0, 1]", format="%.2f",
                                                       help="moyenne pondérée des rangs centiles"),
        },
    )

# ---------------------------------------------------------------- history
st.divider()
st.subheader("Historique des poids")
files = c.weight_files()
if not files:
    c.missing("Historique absent", c.CMD_BACKTEST)
    st.stop()

names = list(files)
pref = c.strategy_names()["C"]
choice = st.selectbox("Stratégie", names, index=names.index(pref) if pref in names else 0, key="pf_hist")
w = c.read_parquet(files[choice])
w.index = pd.DatetimeIndex(w.index)
w = w.loc[:, (w > 0).any()]

tab_area, tab_heat = st.tabs(["Barres empilées", "Carte de chaleur"])
with tab_area:
    top = w.mean().sort_values(ascending=False).index[:7].tolist()
    data = w[top].copy()
    data["Autres"] = w.drop(columns=top).sum(axis=1)
    fig = go.Figure()
    colors = [p[k] for k in c.CATEGORICAL[:7]] + [p["muted"]]
    for col, colr in zip(data.columns, colors):
        fig.add_bar(x=data.index, y=data[col], name=col, marker=dict(color=colr, line=dict(width=0)),
                    hovertemplate="%{y:.1%}")
    c.layout(fig, height=420, ytitle="Poids", yfmt=".0%")
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(hoverformat="%m/%Y")
    fig.update_yaxes(range=[0, 1])
    c.chart(fig, key="pf_area")
with tab_heat:
    order = w.mean().sort_values(ascending=True).index[-40:]
    fig = go.Figure(go.Heatmap(
        z=w[order].T.to_numpy(), x=w.index, y=list(order), colorscale=c.sequential_scale(), zmin=0,
        zmax=float(w.max().max()), colorbar=dict(title="Poids", tickformat=".0%"), xgap=1, ygap=1,
        hovertemplate="%{y} · %{x|%m/%Y}<br>Poids %{z:.1%}<extra></extra>",
    ))
    c.layout(fig, height=640, legend=False, hover="closest")
    c.chart(fig, key="pf_heat")

turnover = c.read_parquet(c.backtest_dir() / "turnover.parquet")
if turnover is not None and choice in turnover:
    t = turnover[choice].dropna().iloc[1:]
    held_n = (w > 0).sum(axis=1).mean()
    k = st.columns(3)
    k[0].metric("Rotation mensuelle moyenne", c.fr_pct(t.mean() / 2), help="moitié de Σ|Δpoids| par rééquilibrage")
    k[1].metric("Frais annuels estimés", c.fr_pct(t.mean() * 12 * c.config().strategy["cost_bps"] / 1e4, 2),
                help=f"{c.config().strategy['cost_bps']} pb × turnover")
    k[2].metric("Lignes détenues (moyenne)", c.fr_num(held_n, 1))
