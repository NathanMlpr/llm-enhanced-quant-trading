# LLM-Enhanced Quantitative Trading

Projet de groupe du cours *Introduction to Python* (Master 222, Université Paris Dauphine – PSL, 2026-2027).

**Question :** les notes qu'un LLM tire des communiqués de résultats des entreprises améliorent-elles une stratégie quantitative classique (le momentum) ?

## Par où commencer

| Je veux… | Aller à |
|---|---|
| voir les résultats et jouer avec | **[le dashboard en ligne](https://ml-finance.kinan.fr)** |
| la théorie et le backtest commenté | [notebook.ipynb](notebook.ipynb) |
| le portefeuille du jour | [main.py](main.py), qui écrit [outputs/weights/sp500/latest.csv](outputs/weights/sp500/latest.csv) |
| changer un réglage | [config.yaml](config.yaml) |
| lire le code | [llmquant/](llmquant/), dans l'ordre ci-dessous |

## Le principe

Chaque début de mois :

1. on prend les entreprises présentes dans l'indice **à cette date** (S&P 500 ou Nasdaq-100) ;
2. on calcule leur **momentum** : rendement des 3 derniers mois ;
3. on prend la **note de leur dernier communiqué de résultats** (SEC, formulaire 8-K, item 2.02), donnée de −1 à +1 par un LLM (Claude Haiku 5.5) qui lit le texte anonymisé ;
4. on classe les entreprises avec 50 % momentum + 50 % note, et on achète les 10 % meilleures (50 actions dans le S&P 500, 10 dans le Nasdaq-100).

On compare : **A** momentum seul, **B** note seule, **C** les deux, **D** l'ETF de l'indice. Pendant l'étude, la note a aussi été calculée avec un dictionnaire financier (Loughran-McDonald), pour savoir si le LLM fait mieux qu'un simple comptage de mots. Son code n'est pas repris dans ce dépôt, pour le garder simple.

## Résultats (2019 – décembre 2026, frais inclus)

| S&P 500 | Sharpe | 1 $ devient |
|---|---|---|
| A – Momentum | 0,57 | 2,24 $ |
| **C – Momentum + LLM** | **0,78** | **3,11 $** |
| C – Momentum + dictionnaire | 0,70 | 2,54 $ |
| SPY | 0,87 | 3,26 $ |

| Nasdaq-100 | Sharpe | 1 $ devient |
|---|---|---|
| A – Momentum | 0,65 | 3,51 $ |
| **B – LLM seul** | **0,99** | **7,52 $** |
| QQQ | 0,90 | 4,43 $ |

- Ajouter la note du LLM au momentum améliore nettement le résultat, sans que l'écart soit significatif au seuil de 5 % (p = 8,7 %).
- Le LLM fait mieux que le dictionnaire.
- Sur une liste fixe de 30 grandes valeurs choisies en 2026, le momentum seul battait SPY : c'était le biais du survivant. D'où les univers « point-in-time ».

## Lancer le projet

Il faut [uv](https://docs.astral.sh/uv/). Les données et les résultats sont déjà dans le dépôt : rien à télécharger pour commencer.

```bash
uv sync                                      # installe les dépendances
uv run streamlit run dashboard/app.py        # dashboard en local (http://localhost:8501)
uv run python main.py --offline              # poids du portefeuille du jour, sans rien télécharger
uv run python main.py                        # pareil, avec les dernières données
uv run pytest                                # tests
```

### Tout recalculer (optionnel)

Les scripts se lancent dans l'ordre :

```bash
uv run python scripts/1_build_universe.py                    # composition historique des indices + prix
uv run python scripts/2_fetch_data.py --universe sp500 ndx   # communiqués SEC (~18 000, plusieurs heures)
uv run python scripts/3_score_filings.py                     # notes du LLM (long ; reprend là où il s'est arrêté)
uv run python scripts/4_run_backtest.py --universe sp500 ndx top30   # backtests -> outputs/backtest/
```

Le LLM se règle dans `config.yaml` (section `llm`) : n'importe quelle API compatible OpenAI fonctionne. La clé se met dans un fichier `.env.local` à la racine (jamais commité), par exemple `LLMQUANT_PROXY_KEY=...`.

## Organisation du dépôt

```text
notebook.ipynb       théorie + backtest commenté (livrable)
main.py              poids du portefeuille du jour (livrable)
config.yaml          tous les réglages : univers, dates, stratégie, LLM
llmquant/            le code, en 4 blocs qui s'enchaînent :
  data/                1. collecte : indices dans le temps, prix, communiqués SEC
  text/                2. texte : anonymisation, notes du LLM
  strategy/            3. stratégie : signaux, choix et poids des actions, backtest
  analysis/            4. analyse : Sharpe, tests statistiques, étude d'événement
scripts/             les 4 étapes pour tout recalculer, numérotées dans l'ordre
dashboard/           application Streamlit
tests/               tests automatiques
data/                données : prix, communiqués, notes, composition des indices
outputs/             résultats des backtests et poids du jour
```

### Lire le code dans l'ordre

1. [llmquant/data/universe.py](llmquant/data/universe.py) : quelles entreprises étaient dans l'indice à chaque date.
2. [llmquant/data/edgar.py](llmquant/data/edgar.py) : téléchargement des communiqués de résultats.
3. [llmquant/text/llm.py](llmquant/text/llm.py) : la consigne donnée au LLM et la lecture de sa réponse.
4. [llmquant/strategy/signals.py](llmquant/strategy/signals.py) : momentum et note valable à une date.
5. [llmquant/strategy/portfolio.py](llmquant/strategy/portfolio.py) : note finale (rangs), choix des actions, poids.
6. [llmquant/strategy/backtest.py](llmquant/strategy/backtest.py) : la stratégie rejouée mois par mois, avec les frais.
7. [llmquant/analysis/metrics.py](llmquant/analysis/metrics.py) : Sharpe et tests statistiques.
