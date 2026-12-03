# Can maths build a better thematic portfolio?

**Project Advanced Mathematics (VUB, 2026-2027) - Koen Hanegreefs**

**Website:** https://portfolio.hanegreefs.com/

## 1. The question

I invest in a few themes I believe in: semiconductors, defense and quantum computing, next to a
plain world ETF. Until now I chose the size of each position by feel.

> **Does mean-variance (Markowitz) optimisation give a better risk-adjusted portfolio of my
> thematic assets than simply giving every asset the same weight, and does the advantage
> survive on data the optimiser has never seen?**

## 2. Data

| | |
|---|---|
| Source | Interactive Brokers historical market data (weekly bars), downloaded on 16 November 2026 |
| Sample | 223 weekly closing prices per asset, week ending 12 Aug 2022 to 13 Nov 2026 (222 weekly returns) |
| Currency | US dollar, prices adjusted for stock splits, **dividends and bond coupons not included** |
| Raw files | `data/raw/<TICKER>.json` (the closes exactly as downloaded) |
| Clean table | `data/prices_weekly.csv` (built by `src/01_prepare_data.py`) |

The ten assets:

| Theme | Ticker | Asset |
|---|---|---|
| Core | URTH | iShares MSCI World ETF |
| Core | IEF | iShares 7-10 Year Treasury Bond ETF |
| Core | GLD | SPDR Gold Shares |
| Semiconductors | SMH | VanEck Semiconductor ETF |
| Semiconductors | NVDA | NVIDIA |
| Semiconductors | ASML | ASML Holding (New York listing) |
| Defense | ITA | iShares U.S. Aerospace & Defense ETF |
| Quantum | IONQ | IonQ |
| Quantum | RGTI | Rigetti Computing |
| Quantum | QBTS | D-Wave Quantum |

The sample starts in August 2022 because that is the first week in which all ten assets trade
(D-Wave Quantum listed on 8 August 2022). More detail on the data: [`data/README.md`](data/README.md).

## 3. Analyses

All analyses are written in Python (`src/`). Run everything with `python run_all.py`.

| # | Script | What it does | Mathematics |
|---|---|---|---|
| 0 | `01_prepare_data.py` | Builds one clean weekly price table from the raw files and checks it | - |
| 1 | `02_risk_correlation.py` | Return, volatility, Sharpe ratio and drawdown per asset; correlation matrix; principal component analysis | covariance matrix, eigenvalues and eigenvectors |
| 2 | `03_efficient_frontier.py` | Minimum-variance and maximum-Sharpe portfolios, the efficient frontier (closed form and numerical), 20 000 random portfolios | constrained optimisation, Lagrange multipliers, linear systems, Monte Carlo |
| 3 | `04_backtest.py` | Out-of-sample test: weights fixed with data up to Dec 2024, performance measured from Jan 2025 to Nov 2026 | train/test split, compounding |

## 4. Main findings

1. **My themes are less diversified than they look.** The average correlation between the ten
   assets is 0.31, but semiconductors, defense and the world ETF all move together
   (correlations of 0.34 to 0.81). Three eigenvectors of the correlation matrix explain 70 % of
   all the variation: a general market factor (42 %), a quantum factor (16 %) and a
   bonds-and-gold factor (12 %).
2. **In hindsight, optimisation helps a lot.** Over the full sample the maximum-Sharpe portfolio
   (56 % gold, 31 % NVIDIA, 9 % defense, 5 % quantum) has a Sharpe ratio of 1.49 against 1.00
   for equal weights. None of 20 000 random portfolios beats it.
3. **Out of sample, most of the advantage disappears.** The maximum-Sharpe portfolio chosen in
   December 2024 promised a Sharpe ratio of 2.14 and delivered 0.70 in 2025-2026. That is only
   slightly better than equal weights (0.64) and worse than simply holding the world ETF (0.75).
4. **Risk can be estimated, return cannot.** Predicted and realised volatility were close
   (22.9 % vs 24.9 % for maximum Sharpe), while the average returns of the training period did
   not repeat. The mathematics is correct, the inputs are noisy.

| Strategy (weights fixed Dec 2024) | Sharpe promised (train) | Sharpe delivered (test) | Test return p.a. | Test volatility | Value of 100 | Max drawdown |
|---|---|---|---|---|---|---|
| Equal weight | 1.24 | 0.64 | 29.3 % | 39.2 % | 151 | -30.0 % |
| Minimum variance | -0.57 | -0.09 | 3.5 % | 5.8 % | 107 | -10.6 % |
| Maximum Sharpe | 2.14 | 0.70 | 21.4 % | 24.9 % | 141 | -22.0 % |
| MSCI World only | 0.59 | 0.75 | 14.9 % | 14.4 % | 130 | -14.9 % |

**Answer to my question:** optimisation is a good tool to control *risk* and to see where my
portfolio is concentrated, but not a machine that produces higher returns. I will use it to
size positions by risk and keep a diversified core, not to chase the weights that looked best
in the past.

## 5. Figures

All figures are exported as PDF in `figures/` by the scripts above (PNG copies for the website
are in `docs/img/`).

| File | Content | Made by |
|---|---|---|
| `fig1_correlation_heatmap.pdf` | Correlation matrix of weekly returns | `02_risk_correlation.py` |
| `fig2_pca.pdf` | Eigenvalues and eigenvectors of the correlation matrix | `02_risk_correlation.py` |
| `fig3_efficient_frontier.pdf` | Efficient frontier, random portfolios, optimal portfolios | `03_efficient_frontier.py` |
| `fig4_optimal_weights.pdf` | Weights of the three portfolios | `03_efficient_frontier.py` |
| `fig5_backtest.pdf` | Out-of-sample growth of 100 and promised vs delivered Sharpe ratio | `04_backtest.py` |

## 6. Repository structure

```
.
├── README.md               this file
├── requirements.txt        Python packages
├── run_all.py              runs the four scripts in order
├── data/
│   ├── README.md           data dictionary and how the data was obtained
│   ├── raw/                weekly closes per asset as downloaded (JSON)
│   └── prices_weekly.csv   clean table used by all analyses
├── src/
│   ├── common.py           settings and shared functions (returns, optimisation, plotting style)
│   ├── 01_prepare_data.py
│   ├── 02_risk_correlation.py
│   ├── 03_efficient_frontier.py
│   └── 04_backtest.py
├── figures/                five figures as PDF
├── results/                all numbers behind the figures and tables (CSV)
└── docs/                   the website (served by GitHub Pages)
    ├── index.html
    ├── style.css
    └── img/                PNG versions of the figures
```

## 7. How to reproduce

```bash
git clone https://github.com/Fomural/thematic-portfolio-optimisation.git
cd thematic-portfolio-optimisation
pip install -r requirements.txt
python run_all.py
```

This rebuilds `data/prices_weekly.csv`, every table in `results/` and every figure in `figures/`.
The random portfolios use a fixed seed, so the output is identical on every run.

## 8. Limitations

- Prices exclude dividends and coupons. This matters most for the bond ETF: IEF paid about
  3.72 dollar per share (roughly 4 % of its price) in the last twelve months of the sample.
- Four years of weekly data is a short and unusual period (AI boom, quantum hype, rising bond yields).
- Everything is in US dollar; as a euro investor I also carry currency risk that is not modelled.
- No transaction costs or taxes; the backtest rebalances to the target weights every week.
- Mean-variance optimisation treats volatility as the only risk and assumes the past mean and
  covariance are good forecasts.

## 9. Use of AI tools

As allowed by the assignment, I used an AI assistant (Claude) to help download the data, write
the code and draft the text. I checked the results and I am responsible for the content.

*This is a study project, not investment advice.*
