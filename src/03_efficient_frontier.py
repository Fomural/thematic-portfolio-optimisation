"""
Analysis 2 - Mean-variance (Markowitz) optimisation on the full sample.

Question answered here: with perfect hindsight, which mix of the ten assets
gave the best trade-off between return and risk?

Outputs
  results/optimal_weights_full_sample.csv
  results/portfolio_stats_full_sample.csv
  results/frontier_long_only.csv
  figures/fig3_efficient_frontier.pdf
  figures/fig4_optimal_weights.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import (AQUA, INK, INK_SOFT, MUTED, N_RANDOM, RESULTS, RISK_FREE, SEED,
                    STRATEGY_COLOURS, SURFACE, TICKERS, annualise, frontier_analytic, frontier_long_only,
                    load_prices, max_sharpe_weights, min_variance_weights, portfolio_stats,
                    save_figure, set_style, weekly_returns)


def main():
    set_style()
    returns = weekly_returns(load_prices())
    mu, cov = annualise(returns)                 # inputs of the model: mu (10) and Sigma (10 x 10)
    n = len(TICKERS)

    # ---- 2a. three portfolios ---------------------------------------------
    weights = pd.DataFrame({
        "Equal weight": np.full(n, 1 / n),
        "Minimum variance": min_variance_weights(cov),
        "Maximum Sharpe": max_sharpe_weights(mu, cov),
    }, index=TICKERS)
    weights.index.name = "ticker"
    weights.to_csv(RESULTS / "optimal_weights_full_sample.csv", float_format="%.4f")
    stats = pd.DataFrame({name: portfolio_stats(w, mu, cov) for name, w in weights.items()},
                         index=["expected_return", "volatility", "sharpe"]).T
    stats.to_csv(RESULTS / "portfolio_stats_full_sample.csv", float_format="%.4f")
    print((weights * 100).round(1).to_string())
    print(stats.round(3).to_string())

    # ---- 2b. efficient frontiers ------------------------------------------
    targets, vols, _ = frontier_long_only(mu, cov)                 # numerical, no short selling
    pd.DataFrame({"target_return": targets, "volatility": vols}
                 ).to_csv(RESULTS / "frontier_long_only.csv", index=False, float_format="%.4f")
    grid = np.linspace(-0.05, 1.25, 300)
    vols_analytic, w_gmv_short, (A, B, C, D) = frontier_analytic(mu, cov, grid)   # closed form, shorts allowed
    print(f"closed-form constants: A={A:.2f} B={B:.2f} C={C:.2f} D={D:.2f}")
    print(f"unconstrained min-variance: return {B / A:.4f}, volatility {np.sqrt(1 / A):.4f}")
    print("unconstrained min-variance weights (%):", np.round(w_gmv_short * 100, 1))

    # ---- 2c. Monte Carlo: random long-only portfolios ---------------------
    rng = np.random.default_rng(SEED)
    random_w = rng.dirichlet(np.ones(n), size=N_RANDOM)            # each row >= 0 and sums to 1
    random_ret = random_w @ mu.values
    random_vol = np.sqrt(np.einsum("ij,jk,ik->i", random_w, cov.values, random_w))
    random_sharpe = (random_ret - RISK_FREE) / random_vol
    beaten = (random_sharpe > stats.loc["Maximum Sharpe", "sharpe"]).mean()
    print(f"random portfolios: best Sharpe {random_sharpe.max():.3f}, "
          f"share beating the optimiser {beaten:.2%}, "
          f"share beating equal weight {(random_sharpe > stats.loc['Equal weight', 'sharpe']).mean():.1%}")

    # ---- figure 3: the efficient frontier ---------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    sequential = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    cloud = ax.scatter(random_vol * 100, random_ret * 100, c=random_sharpe, cmap=sequential,
                       s=4, linewidths=0, rasterized=True, zorder=1)
    colourbar = fig.colorbar(cloud, ax=ax, fraction=0.035, pad=0.02)
    colourbar.outline.set_visible(False)
    colourbar.set_label("Sharpe ratio of random portfolio")

    ax.plot(vols_analytic * 100, grid * 100, color=MUTED, linewidth=1.3, linestyle=(0, (4, 3)), zorder=2)
    ax.plot(vols * 100, targets * 100, color=INK, linewidth=2.2, zorder=3)
    # capital market line: from the risk-free rate through the maximum-Sharpe portfolio
    ms_ret, ms_vol, ms_sharpe = stats.loc["Maximum Sharpe"]
    line_x = np.array([0, 62])
    ax.plot(line_x, RISK_FREE * 100 + ms_sharpe * line_x, color=AQUA, linewidth=1.3, zorder=2)

    halo = dict(facecolor=SURFACE, alpha=0.85, edgecolor="none", pad=1.5)   # keeps labels readable on the cloud
    label_left = {"GLD", "IEF"}                                    # labels placed left/below to avoid overlaps
    for ticker in TICKERS:                                         # the ten single assets
        x, y = np.sqrt(cov.loc[ticker, ticker]) * 100, mu[ticker] * 100
        if x <= 62:
            ax.scatter(x, y, s=26, color=INK_SOFT, edgecolors="white", linewidths=1, zorder=4)
            offset, align = ((8, -13), "left") if ticker == "IEF" else ((-7, -3), "right") if ticker in label_left else ((7, -3), "left")
            ax.annotate(ticker, (x, y), xytext=offset, textcoords="offset points", fontsize=9,
                        color=INK_SOFT, ha=align, bbox=halo, zorder=5)
    offsets = {"Equal weight": (11, -11), "Minimum variance": (14, 9), "Maximum Sharpe": (-12, 12)}
    aligns = {"Equal weight": "left", "Minimum variance": "left", "Maximum Sharpe": "right"}
    for name, row in stats.iterrows():
        x, y = row["volatility"] * 100, row["expected_return"] * 100
        if x <= 62:
            ax.scatter(x, y, s=110, color=STRATEGY_COLOURS[name], edgecolors="white", linewidths=2, zorder=6)
            ax.annotate(f"{name}\nSharpe {row['sharpe']:.2f}", (x, y), xytext=offsets[name],
                        textcoords="offset points", fontsize=9.5, fontweight="bold",
                        color=INK, ha=aligns[name], bbox=halo, zorder=7)
    ax.text(61.5, 80.5, "efficient frontier (long-only)", fontsize=9, color=INK, ha="right", va="center")
    ax.text(47.5, 99, "frontier if short selling\nwere allowed (closed form)", fontsize=9, color=MUTED,
            ha="right", va="center")
    ax.text(61.5, RISK_FREE * 100 + ms_sharpe * 61.5 + 1.5, "capital market line", fontsize=9, color="#0e7a54",
            ha="right", va="bottom", rotation=np.degrees(np.arctan(ms_sharpe)), rotation_mode="anchor",
            transform_rotates_text=True)
    ax.set_xlim(0, 62)
    ax.set_ylim(-10, 105)
    ax.set_xlabel("risk: annualised volatility (%)")
    ax.set_ylabel("expected return: annualised mean (%)")
    ax.set_title("The efficient frontier of ten thematic assets, Aug 2022 - Nov 2026")
    note = "Not shown (off the scale): IONQ, RGTI, QBTS with 98-184 % volatility"
    if stats.loc["Equal weight", "volatility"] * 100 > 62:
        note = "Not shown (off the scale): the three quantum stocks and the equal-weight portfolio"
    ax.text(0.99, 0.015, note, transform=ax.transAxes, fontsize=8.5, color=MUTED, ha="right")
    save_figure(fig, "fig3_efficient_frontier")
    plt.close(fig)

    # ---- figure 4: what the optimiser actually buys -----------------------
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    positions = np.arange(n)
    width = 0.27
    for k, name in enumerate(weights.columns):
        bars = ax.bar(positions + (k - 1) * width, weights[name] * 100, width * 0.92,
                      color=STRATEGY_COLOURS[name], label=name)
        for bar, value in zip(bars, weights[name] * 100):
            if value >= 15:
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.0f}%",
                        ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(positions, TICKERS)
    ax.set_ylabel("portfolio weight (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper right")
    ax.set_ylim(0, max(80, weights.values.max() * 100 + 12))
    ax.set_title("The optimiser concentrates: most assets get a weight of zero")
    save_figure(fig, "fig4_optimal_weights")
    plt.close(fig)


if __name__ == "__main__":
    main()
