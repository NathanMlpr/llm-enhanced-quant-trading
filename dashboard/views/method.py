import common as c
import pandas as pd
import streamlit as st

st.title("Méthode")
cfg = c.config()
s, d = cfg.strategy, cfg.dates
p = c.pal()
cutoff = pd.Timestamp(cfg.llm["knowledge_cutoff"])
post = cutoff.normalize() + pd.offsets.MonthBegin(1)
rets = c.returns()
if rets is not None:
    end = rets.index.max()
else:
    from llmquant.strategy.backtest import resolve_backtest_end

    end = resolve_backtest_end(cfg)
n_rebal = len(pd.date_range(d["backtest_start"], end, freq="MS"))
u = c.universe_obj()
if u.is_fixed:
    survivor = f"biais du survivant : liste fixe de {len(u.tickers)} actions choisie en 2026, après coup"
else:
    cov = c.read_csv(c.backtest_dir() / "coverage.csv")
    share = f" : {c.fr_pct(cov['couverture'].mean())} des membres négociables en moyenne" if cov is not None else ""
    survivor = ("biais du survivant résiduel : les entreprises disparues (rachetées, en faillite) "
                f"n'ont plus de cours sur Yahoo Finance{share}")
n_post = max(len(pd.date_range(post, end, freq="MS")), 0)

node = 'shape=box style="rounded,filled" fillcolor="#f0efec" color="#c3c2b7" fontcolor="#0b0b0b" fontname="sans-serif" fontsize=13 margin="0.15,0.08"'
txt = 'fillcolor="#fbe3d6" color="#eb6834"'
mom = 'fillcolor="#d7e6f8" color="#2a78d6"'
dot = f"""
digraph G {{
  rankdir=TB; bgcolor="transparent"; nodesep=0.4; ranksep=0.25;
  node [{node}];
  edge [color="{p['muted']}" arrowsize=0.6];
  sec  [label="Communiqué de résultats\\n8-K 2.02 · EX-99.1 (SEC)" {txt}];
  anon [label="Anonymisation\\nnom, ticker, marques" {txt}];
  llm  [label="Note [-1, 1]\\nLLM" {txt}];
  uni  [label="{c.universe_label()}\\nmembres à chaque date" {mom}];
  yf   [label="Cours ajustés\\nYahoo Finance" {mom}];
  momn [label="Momentum\\n{s['momentum_lookback']} jours" {mom}];
  comp [label="Composite\\n(1 − w)·rang momentum\\n+ w·rang texte"];
  pf   [label="Top {s['top_k']}, pondéré selon les notes\\nplafond {int(100 * s['max_weight'])} %, mensuel"];
  bt   [label="Backtest, frais {s['cost_bps']} pb\\nvs {' · '.join(cfg.benchmarks)} · équipondéré"];
  sec -> anon -> llm -> comp;
  uni -> yf -> momn -> comp;
  comp -> pf -> bt;
}}
"""
c1, c2 = st.columns([4, 5])
with c1:
    st.graphviz_chart(dot, width="content")
with c2:
    st.subheader("Versions")
    st.table(pd.DataFrame({
        "Poids du texte w": ["0", "1", c.fr_num(float(s["llm_weight"]))],
        "Signal": ["momentum seul", "note du communiqué seule", "hybride"],
    }, index=["A", "B", "C"]))
    st.subheader("Périodes")
    st.table(pd.DataFrame({
        "Début": [c.fr_date(d["backtest_start"]), c.fr_date(d["oos_start"]), c.fr_date(post)],
        "Rôle": ["calibrage : seule période pour choisir les paramètres",
                 "hors échantillon : paramètres figés",
                 "après la coupure du LLM : aucune contamination possible"],
    }, index=["Calibrage", "Hors échantillon", "Après coupure"]))
st.subheader("Règles anti-biais")
st.table(pd.DataFrame({"Parade": [
    "note utilisable au plus tôt à la clôture de la date de disponibilité (acceptation EDGAR avant 9 h 30, sinon jour suivant)",
    "ordre passé à la clôture du rééquilibrage, rendement à partir du lendemain",
    "nom, ticker, sites et marques masqués avant l'envoi au LLM",
    f"connaissances du LLM arrêtées au {c.fr_date(cutoff)} : fenêtre propre à partir de {c.fr_date(post)}",
    "grille de sensibilité calculée sur 2019-2022 uniquement",
    f"{s['cost_bps']} pb × turnover à chaque rééquilibrage",
]}, index=["Point-in-time", "Exécution", "Anonymisation", "Coupure du LLM", "Calibrage / test", "Frais"]))

st.subheader("Limites")
st.table(pd.DataFrame({"": [
    survivor,
    f"petit échantillon : {n_rebal} rééquilibrages, {n_post} mois après la coupure du LLM",
    "anonymisation imparfaite : chiffres, segments et dirigeants restent identifiants",
    "test de Sharpe (Jobson-Korkie-Memmel) supposant des rendements i.i.d. normaux",
    "étude d'événement : quintiles calculés sur l'échantillon entier (descriptif, pas une stratégie)",
]}, index=["Survivant", "Échantillon", "Anonymisation", "Statistiques", "Événements"]))

# ---------------------------------------------------------------- residual survivorship bias
cov = c.read_csv(c.backtest_dir() / "coverage.csv") if not u.is_fixed else None
rets_all = c.returns()
ew_etf = [b for b in cfg.benchmarks if b in ("RSP", "QQEW")]
if cov is not None and rets_all is not None and ew_etf and c.EW_NAME in rets_all:
    import plotly.graph_objects as go

    st.subheader("Biais du survivant résiduel")
    left, right = st.columns(2)
    with left:
        cov["date"] = pd.to_datetime(cov["date"])
        fig = go.Figure(go.Scatter(x=cov["date"], y=cov["couverture"], mode="lines",
                                   line=dict(color=p["blue"], width=2), hovertemplate="%{y:.1%}<extra></extra>"))
        c.layout(fig, height=280, ytitle="Membres négociables", yfmt=".0%", legend=False)
        fig.update_yaxes(range=[0.8, 1.0])
        c.chart(fig, key="me_cov")
    with right:
        eq = c.equity(rets_all[[c.EW_NAME, ew_etf[0]]])
        fig = go.Figure()
        for name in eq.columns:
            stl = c.series_style(name)
            fig.add_scatter(x=eq.index, y=eq[name], name=name, mode="lines",
                            line=dict(color=p["orange"] if name == c.EW_NAME else p["ink2"], dash=stl["dash"], width=2),
                            hovertemplate="%{y:.1f}")
        c.layout(fig, height=280, ytitle="Valeur (base 100)")
        c.chart(fig, key="me_ew")
    gap = (1 + rets_all[c.EW_NAME]).prod() ** (252 / len(rets_all)) - (1 + rets_all[ew_etf[0]]).prod() ** (252 / len(rets_all))
    st.caption(f"Univers équipondéré − {ew_etf[0]} : {c.fr_num(100 * gap, 1, signed=True)} pt par an")
