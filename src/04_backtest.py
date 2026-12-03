"""
Analysis 3 - Out-of-sample backtest: does the optimisation survive contact with the future?

Method
  1. TRAIN  (Aug 2022 - Dec 2024): estimate mu and Sigma, compute the weights.
  2. TEST   (Jan 2025 - Nov 2026): hold those weights (rebalanced every week)
     on data the optimiser has never seen, and measure what really happened.

Outputs
  results/backtest_weights.csv        weights chosen at the end of the training period
  results/backtest_performance.csv    what was promised (train) vs what was delivered (test)
  results/backtest_wealth.csv         growth of 100 invested at the start of the test period
  figures/fig5_backtest.pdf
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (INK, INK_SOFT, RESULTS, STRATEGY_COLOURS, TICKERS, TRAIN_END, annualise,
                    load_prices, max_sharpe_weights, min_variance_weights, performance,
                    save_figure, set_style, weekly_returns)


def main():
    set_style()
    returns = weekly_returns(load_prices())
    train = returns.loc[:TRAIN_END]
    test = returns.loc[TRAIN_END:].iloc[1:]          # strictly after the training period
    print(f"train: {len(train)} weeks ({train.index[0].date()} to {train.index[-1].date()})")
    print(f"test : {len(test)} weeks ({test.index[0].date()} to {test.index[-1].date()})")

    # ---- weights are decided using ONLY the training data -----------------
    mu, cov = annualise(train)
    n = len(TICKERS)
    world_only = np.zeros(n)
    world_only[TICKERS.index("URTH")] = 1.0
    weights = pd.DataFrame({
        "Equal weight": np.full(n, 1 / n),
        "Minimum variance": min_variance_weights(cov),
        "Maximum Sharpe": max_sharpe_weights(mu, cov),
        "MSCI World only": world_only,
    }, index=TICKERS)
    weights.index.name = "ticker"
    weights.to_csv(RESULTS / "backtest_weights.csv", float_format="%.4f")
    print((weights * 100).round(1).to_string())

    # ---- portfolio return each week = sum of weight x asset return --------
    rows = []
    wealth = pd.DataFrame(index=test.index)
    for name, w in weights.items():
        in_sample = performance(train @ w.values)
        out_sample = performance(test @ w.values)
        wealth[name] = 100 * (1 + test @ w.values).cumprod()
        rows.append({
            "strategy": name,
            "train_return": in_sample["mean_return"], "train_volatility": in_sample["volatility"],
            "train_sharpe": in_sample["sharpe"],
            "test_return": out_sample["mean_return"], "test_volatility": out_sample["volatility"],
            "test_sharpe": out_sample["sharpe"], "test_cagr": out_sample["cagr"],
            "test_total_return": out_sample["total_return"], "test_max_drawdown": out_sample["max_drawdown"],
        })
    table = pd.DataFrame(rows).set_index("strategy")
    table.to_csv(RESULTS / "backtest_performance.csv", float_format="%.4f")
    wealth.index.name = "week_ending"
    wealth.to_csv(RESULTS / "backtest_wealth.csv", float_format="%.2f")
    print(table.round(3).T.to_string())

    # ---- figure 5 ---------------------------------------------------------
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.75, 1]})
    start = test.index[0] - pd.Timedelta(days=7)                 # the moment the money is invested
    for name in weights.columns:
        series = pd.concat([pd.Series([100.0], index=[start]), wealth[name]])
        left.plot(series.index, series.values, color=STRATEGY_COLOURS[name],
                  linewidth=1.6 if name == "MSCI World only" else 2.2)
    # direct labels at the end of each line, nudged apart so they never overlap
    ends = wealth.iloc[-1].sort_values()
    label_y, previous = {}, -np.inf
    span = wealth.values.max() - wealth.values.min()
    for name, value in ends.items():
        label_y[name] = max(value, previous + 0.065 * span)
        previous = label_y[name]
    for name, value in ends.items():
        left.annotate(f"{name}  {value:.0f}", (wealth.index[-1], value),
                      xytext=(wealth.index[-1] + pd.Timedelta(days=12), label_y[name]),
                      fontsize=9, color=INK, va="center")
    left.axhline(100, color="#c3c2b7", linewidth=0.8)
    left.set_xlim(start, wealth.index[-1] + pd.Timedelta(days=210))
    left.set_xticks(pd.date_range("2025-01-01", "2026-10-01", freq="QS"))
    left.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    left.set_ylabel("value of 100 invested on 27 Dec 2024")
    left.set_title("Out-of-sample: 2025 - Nov 2026, weights fixed in Dec 2024")

    y = np.arange(len(table))[::-1]
    height = 0.36
    right.barh(y + height / 2, table["train_sharpe"], height, color="#c3c2b7", label="promised (training period)")
    right.barh(y - height / 2, table["test_sharpe"], height,
               color=[STRATEGY_COLOURS[s] for s in table.index], label="delivered (test period)")
    for yi, (promised, delivered) in zip(y, zip(table["train_sharpe"], table["test_sharpe"])):
        for value, dy in ((promised, height / 2), (delivered, -height / 2)):
            right.text(value + (0.04 if value >= 0 else -0.04), yi + dy, f"{value:.2f}", va="center",
                       ha="left" if value >= 0 else "right", fontsize=9, color=INK)
    right.axvline(0, color="#c3c2b7", linewidth=0.8)
    right.set_yticks(y, [s.replace(" ", "\n", 1) for s in table.index], fontsize=9)
    right.grid(axis="y", visible=False)
    low, high = table[["train_sharpe", "test_sharpe"]].values.min(), table[["train_sharpe", "test_sharpe"]].values.max()
    right.set_xlim(min(low - 0.45, -0.2), high + 0.45)
    right.set_xlabel("Sharpe ratio")
    right.set_title("Promised vs delivered", pad=18)
    right.text(0, 1.0, "grey = Sharpe in training, colour = Sharpe in test", transform=right.transAxes,
               fontsize=8.5, color=INK_SOFT, ha="left", va="bottom")
    fig.tight_layout()
    save_figure(fig, "fig5_backtest")
    plt.close(fig)


if __name__ == "__main__":
    main()
