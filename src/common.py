"""
common.py - shared settings and helper functions for the whole project.

Every analysis script imports from this file, so that
  * the settings (risk-free rate, train/test split, colours) are defined once,
  * the maths (returns, portfolio statistics, optimisation) is written once.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --------------------------------------------------------------------------
# 1. Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
WEB_IMG = ROOT / "docs" / "img"
for folder in (FIGURES, RESULTS, WEB_IMG):
    folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 2. Project settings
# --------------------------------------------------------------------------
WEEKS_PER_YEAR = 52          # used to annualise weekly numbers
RISK_FREE = 0.04             # 4 % per year, roughly the average US T-bill yield 2022-2026
TRAIN_END = "2024-12-27"     # last week of the training (estimation) period
N_RANDOM = 20_000            # number of random portfolios in the Monte Carlo cloud
SEED = 42                    # fixed seed so the random cloud is reproducible

# The ten assets, grouped by theme (order is used in every table and figure)
ASSETS = {
    "URTH": ("iShares MSCI World ETF", "Core"),
    "IEF":  ("iShares 7-10 Year Treasury Bond ETF", "Core"),
    "GLD":  ("SPDR Gold Shares", "Core"),
    "SMH":  ("VanEck Semiconductor ETF", "Semiconductors"),
    "NVDA": ("NVIDIA", "Semiconductors"),
    "ASML": ("ASML Holding", "Semiconductors"),
    "ITA":  ("iShares U.S. Aerospace & Defense ETF", "Defense"),
    "IONQ": ("IonQ", "Quantum"),
    "RGTI": ("Rigetti Computing", "Quantum"),
    "QBTS": ("D-Wave Quantum", "Quantum"),
}
TICKERS = list(ASSETS)

# --------------------------------------------------------------------------
# 3. Figure style (one consistent look for all figures)
# --------------------------------------------------------------------------
INK = "#0b0b0b"
INK_SOFT = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
STRATEGY_COLOURS = {
    "Equal weight": BLUE,
    "Minimum variance": ORANGE,
    "Maximum Sharpe": AQUA,
    "MSCI World only": INK_SOFT,
}


def set_style():
    """Apply the shared matplotlib style."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_SOFT, "ytick.labelcolor": INK_SOFT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2.0,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def save_figure(fig, name):
    """Save a figure as PDF (for the repository) and PNG (for the website)."""
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(WEB_IMG / f"{name}.png", dpi=200, bbox_inches="tight")
    print(f"  saved figures/{name}.pdf and docs/img/{name}.png")


# --------------------------------------------------------------------------
# 4. Data helpers
# --------------------------------------------------------------------------
def load_prices():
    """Weekly closing prices (rows = week-ending Fridays, columns = tickers)."""
    prices = pd.read_csv(DATA / "prices_weekly.csv", index_col="week_ending", parse_dates=True)
    return prices[TICKERS]


def weekly_returns(prices):
    """Simple weekly returns r_t = P_t / P_(t-1) - 1."""
    return prices.pct_change().dropna()


def annualise(returns):
    """Annualised mean vector (mu) and covariance matrix (Sigma) from weekly returns."""
    mu = returns.mean() * WEEKS_PER_YEAR
    cov = returns.cov() * WEEKS_PER_YEAR
    return mu, cov


def max_drawdown(returns):
    """Largest peak-to-trough loss of the wealth curve built from the returns."""
    wealth = (1 + returns).cumprod()
    running_peak = wealth.cummax()
    return float((wealth / running_peak - 1).min())


def performance(returns, rf=RISK_FREE):
    """Summary statistics for one weekly return series."""
    n_years = len(returns) / WEEKS_PER_YEAR
    total = float((1 + returns).prod() - 1)
    mean = float(returns.mean() * WEEKS_PER_YEAR)
    vol = float(returns.std() * np.sqrt(WEEKS_PER_YEAR))
    return {
        "mean_return": mean,                               # arithmetic, annualised
        "volatility": vol,                                 # annualised standard deviation
        "sharpe": (mean - rf) / vol,
        "cagr": (1 + total) ** (1 / n_years) - 1,          # geometric growth rate
        "total_return": total,
        "max_drawdown": max_drawdown(returns),
    }


# --------------------------------------------------------------------------
# 5. Portfolio mathematics
# --------------------------------------------------------------------------
def portfolio_stats(w, mu, cov, rf=RISK_FREE):
    """Expected return w'mu, volatility sqrt(w'Sigma w) and Sharpe ratio of weights w."""
    w = np.asarray(w)
    ret = float(w @ np.asarray(mu))
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    return ret, vol, (ret - rf) / vol


def _solve(objective, n, extra_constraints=(), start=None):
    """Minimise `objective` over long-only weights that sum to 1 (SLSQP)."""
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_constraints]
    bounds = [(0.0, 1.0)] * n                      # long-only: 0 <= w_i <= 1
    w0 = np.full(n, 1.0 / n) if start is None else start
    result = minimize(objective, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"ftol": 1e-10, "maxiter": 1000})
    # Accept the answer only if every constraint really holds (SLSQP sometimes stops
    # with a harmless line-search warning when it is already at the optimum).
    violation = max(abs(c["fun"](result.x)) for c in constraints)
    if violation > 1e-7 or result.x.min() < -1e-7:
        raise RuntimeError(f"optimiser did not find a feasible portfolio: {result.message}")
    w = np.clip(result.x, 0, None)
    return w / w.sum()


def min_variance_weights(cov):
    """Long-only global minimum-variance portfolio: minimise w'Sigma w."""
    S = np.asarray(cov)
    return _solve(lambda w: w @ S @ w, len(S))


def max_sharpe_weights(mu, cov, rf=RISK_FREE):
    """Long-only maximum-Sharpe (tangency) portfolio: maximise (w'mu - rf)/sqrt(w'Sigma w)."""
    m, S = np.asarray(mu), np.asarray(cov)
    n = len(m)

    def negative_sharpe(w):
        return -(w @ m - rf) / np.sqrt(w @ S @ w)

    # The problem is not convex in this form, so try several starting points
    # (equal weights + 100 % in each single asset) and keep the best solution.
    starts = [np.full(n, 1.0 / n)] + [np.eye(n)[i] * 0.9 + 0.1 / n for i in range(n)]
    best = min((_solve(negative_sharpe, n, start=s) for s in starts), key=negative_sharpe)
    return best


def frontier_long_only(mu, cov, n_points=60):
    """Long-only efficient frontier: for each target return, the lowest possible volatility."""
    m, S = np.asarray(mu), np.asarray(cov)
    n = len(m)
    w_min = min_variance_weights(S)
    targets = np.linspace(w_min @ m, m.max(), n_points)
    vols, weights = [], []
    w = w_min
    for target in targets:
        hit_target = {"type": "eq", "fun": lambda w, t=target: w @ m - t}
        # start each problem from the previous solution (a "warm start")
        w = _solve(lambda w: w @ S @ w, n, extra_constraints=[hit_target], start=w)
        vols.append(np.sqrt(w @ S @ w))
        weights.append(w)
    return targets, np.array(vols), np.array(weights)


def frontier_analytic(mu, cov, targets):
    """
    Closed-form (Lagrange multiplier) frontier when short selling is allowed.

    With A = 1'S^-1 1, B = 1'S^-1 mu, C = mu'S^-1 mu and D = AC - B^2 the minimum
    variance for a target return m is  sigma^2(m) = (A m^2 - 2 B m + C) / D.
    """
    m, S = np.asarray(mu), np.asarray(cov)
    ones = np.ones(len(m))
    S_inv_1 = np.linalg.solve(S, ones)       # solves S x = 1  (no explicit inverse needed)
    S_inv_mu = np.linalg.solve(S, m)         # solves S x = mu
    A, B, C = ones @ S_inv_1, ones @ S_inv_mu, m @ S_inv_mu
    D = A * C - B ** 2
    variance = (A * targets ** 2 - 2 * B * targets + C) / D
    w_gmv = S_inv_1 / A                      # unconstrained minimum-variance weights
    return np.sqrt(variance), w_gmv, (A, B, C, D)
