import re
import textwrap

import common as c
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.title("Entreprises")
p = c.pal()

rel = c.releases()
px = c.prices()
if rel.empty:
    c.missing("Communiqués absents", c.CMD_FETCH)
    st.stop()

cfg = c.config()
names = rel.drop_duplicates("ticker").set_index("ticker")["company_name"].to_dict()
tickers = [t for t in cfg.universe if t in names]
ticker = st.selectbox("Entreprise", tickers, format_func=lambda t: f"{t} · {names[t]}", key=f"co_ticker_{c.universe()}")

scores = c.scores()
scorer = "llm" if not scores.empty else None
r = rel[rel["ticker"] == ticker].sort_values("available_date").reset_index(drop=True)
COMPONENTS = ["overall", "tone", "guidance", "results", "risk", "confidence", "rationale"]
if scorer:
    sub = scores[scores["ticker"] == ticker].set_index("accession")[COMPONENTS].add_prefix("llm_")
    r = r.join(sub, on="accession")


def _wrap(s) -> str:
    return "<br>".join(textwrap.wrap(str(s), 70)) if isinstance(s, str) else ""


# ---------------------------------------------------------------- price chart with releases
if px is None:
    c.missing("Prix absents", c.CMD_FETCH)
else:
    prices = px[0][ticker].dropna() if ticker in px[0] else pd.Series(dtype=float)
    fig = go.Figure()
    fig.add_scatter(x=prices.index, y=prices, mode="lines", name="Cours ajusté",
                    line=dict(color=p["ink2"], width=1.4), hovertemplate="%{y:.2f} $<extra></extra>")
    if len(prices):
        pos = prices.index.searchsorted(r["available_date"], side="left").clip(0, len(prices) - 1)
        r["price"] = prices.iloc[pos].to_numpy()
        if scorer:
            col = f"{scorer}_overall"
            scored = r[r[col].notna()]
            unscored = r[r[col].isna()]
            custom = np.column_stack([
                scored["available_date"].dt.strftime("%d/%m/%Y"),
                scored[[f"{scorer}_{k}" for k in ("overall", "tone", "guidance", "results", "risk", "confidence")]].to_numpy(),
                [_wrap(x) for x in scored[f"{scorer}_rationale"]],
            ])
            fig.add_scatter(
                x=scored["available_date"], y=scored["price"], mode="markers", name="Communiqué",
                marker=dict(size=12, color=scored[col], colorscale=c.diverging_scale(), cmin=-1, cmax=1,
                            line=dict(color=p["ink"], width=1),
                            colorbar=dict(title="Note", tickvals=[-1, -0.5, 0, 0.5, 1], len=0.8)),
                customdata=custom,
                hovertemplate="<b>%{customdata[0]}</b><br>Note globale <b>%{customdata[1]:.2f}</b>"
                              "<br>Ton %{customdata[2]:.2f} · Perspectives %{customdata[3]:.2f}"
                              "<br>Résultats %{customdata[4]:.2f} · Risques %{customdata[5]:.2f}"
                              "<br>Confiance %{customdata[6]:.2f}<br><i>%{customdata[7]}</i><extra></extra>",
            )
        else:
            unscored = r
        if len(unscored):
            fig.add_scatter(x=unscored["available_date"], y=unscored["price"], mode="markers", name="Non noté",
                            marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(color=p["muted"], width=1.5)),
                            hovertemplate="%{x|%d/%m/%Y} · non noté<extra></extra>")
    c.add_period_marks(fig, prices.index.min(), prices.index.max())
    c.layout(fig, height=440, ytitle="Cours ajusté ($)", hover="closest")
    st.subheader(f"Cours et communiqués · {c.llm_label() if scorer else 'aucune note'}")
    c.chart(fig, key="co_price")

# ---------------------------------------------------------------- releases table
st.subheader("Communiqués de résultats (8-K, item 2.02)")
table = pd.DataFrame({
    "Utilisable le": r["available_date"],
    "Accepté (New York)": r["acceptance_datetime"],
    "Caractères": r["n_chars"],
})
if "llm_overall" in r:
    table["Note LLM"] = r["llm_overall"]
table["Document SEC"] = r["doc_url"]
table = table.iloc[::-1]
event = st.dataframe(
    table, hide_index=True, width="stretch", height=320, on_select="rerun", selection_mode="single-row",
    key=f"co_table_{ticker}",
    column_config={
        "Utilisable le": st.column_config.DateColumn(format="DD/MM/YYYY", help="premier jour de bourse où l'information est exploitable"),
        "Accepté (New York)": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
        "Caractères": st.column_config.NumberColumn(format="%d"),
        "Note LLM": st.column_config.NumberColumn(format="%.2f"),
        "Document SEC": st.column_config.LinkColumn(display_text="EX-99.1 ↗"),
    },
)
rows = event.selection.rows if event is not None else []
pick = table.index[rows[0]] if rows else table.index[0]
row = r.loc[pick]

# ---------------------------------------------------------------- selected release
st.subheader(f"Communiqué du {c.fr_date(row['available_date'])}")
if scorer:
    comp = {}
    if pd.notna(row.get("llm_overall")):
        comp[c.llm_label()] = {k: row[f"llm_{k}"] for k in COMPONENTS}
    if comp:
        cmp = pd.DataFrame(comp).T.rename(columns={"overall": "Globale", "tone": "Ton", "guidance": "Perspectives",
                                                    "results": "Résultats", "risk": "Risques",
                                                    "confidence": "Confiance", "rationale": "Justification"})
        st.dataframe(cmp, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f")
                                    for k in ("Globale", "Ton", "Perspectives", "Résultats", "Risques", "Confiance")}
                     | {"Justification": st.column_config.TextColumn(width="large")})
    else:
        st.caption("Communiqué non noté")

path = c.ROOT / str(row["text_path"])
if not path.is_file():
    c.missing("Texte absent", c.CMD_FETCH)
else:
    from llmquant.text.anonymize import anonymize

    original = path.read_text(encoding="utf-8", errors="replace")
    anon = anonymize(original, ticker, row["company_name"])
    counts = {tag: len(re.findall(re.escape(tag), anon)) - len(re.findall(re.escape(tag), original))
              for tag in ("the Company", "The Company", "[TICKER]", "[BRAND]", "[WEBSITE]", "[EMAIL]")}
    k = st.columns(5)
    k[0].metric("Nom masqué", counts["the Company"] + counts["The Company"])
    k[1].metric("[TICKER]", counts["[TICKER]"])
    k[2].metric("[BRAND]", counts["[BRAND]"])
    k[3].metric("[WEBSITE] / [EMAIL]", counts["[WEBSITE]"] + counts["[EMAIL]"])
    k[4].link_button("Document SEC ↗", row["doc_url"], width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown("**Original**")
        st.code(original, language=None, wrap_lines=True, height=480)
    with right:
        st.markdown("**Envoyé au LLM (anonymisé)**")
        st.code(anon, language=None, wrap_lines=True, height=480)
