"""
Analysis 1 - Risk, return and how the assets move together.

Outputs
  results/asset_stats.csv            risk/return table per asset
  results/correlation_matrix.csv     10 x 10 correlation matrix
  results/pca_eigenvalues.csv        eigenvalues of the correlation matrix
  results/pca_loadings.csv           first three eigenvectors
  figures/fig1_correlation_heatmap.pdf
  figures/fig2_pca.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import (ASSETS, BLUE, INK, INK_SOFT, ORANGE, RED, RESULTS, TICKERS,
                    load_prices, performance, save_figure, set_style, weekly_returns)


def main():
    set_style()
    prices = load_prices()
    returns = weekly_returns(prices)
    print(f"{len(returns)} weekly returns, {returns.index[0].date()} to {returns.index[-1].date()}")

    # ---- 1a. risk / return table ------------------------------------------
    stats = pd.DataFrame({t: performance(returns[t]) for t in TICKERS}).T
    stats.insert(0, "theme", [ASSETS[t][1] for t in TICKERS])
    stats.index.name = "ticker"
    stats.to_csv(RESULTS / "asset_stats.csv", float_format="%.4f")
    print(stats.round(3).to_string())

    # ---- 1b. correlation matrix -------------------------------------------
    corr = returns.corr()
    corr.to_csv(RESULTS / "correlation_matrix.csv", float_format="%.4f")
    off_diagonal = corr.values[np.triu_indices(len(corr), k=1)]
    print(f"average pairwise correlation: {off_diagonal.mean():.3f}")

    # diverging colour map: blue = negative, grey = zero, red = positive
    cmap = LinearSegmentedColormap.from_list("blue_grey_red", ["#184f95", BLUE, "#f0efec", RED, "#8f1f1f"])
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(TICKERS)), TICKERS)
    ax.set_yticks(range(len(TICKERS)), TICKERS)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # white gaps between cells + the number inside every cell
    ax.set_xticks(np.arange(-0.5, len(TICKERS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TICKERS)), minor=True)
    ax.grid(which="minor", color="#fcfcfb", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(len(TICKERS)):
        for j in range(len(TICKERS)):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(value) > 0.6 else INK)
    colourbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colourbar.outline.set_visible(False)
    colourbar.set_label("correlation of weekly returns")
    ax.set_title("Only bonds and gold move differently from the tech themes")
    save_figure(fig, "fig1_correlation_heatmap")
    plt.close(fig)

    # ---- 1c. eigen-decomposition (PCA) of the correlation matrix ----------
    # corr = V diag(lambda) V'  ; eigh returns eigenvalues in ascending order
    eigenvalues, eigenvectors = np.linalg.eigh(corr.values)
    order = np.argsort(eigenvalues)[::-1]                  # largest first
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    # sign convention: make the largest loading of every eigenvector positive
    for k in range(eigenvectors.shape[1]):
        if eigenvectors[np.abs(eigenvectors[:, k]).argmax(), k] < 0:
            eigenvectors[:, k] *= -1
    share = eigenvalues / eigenvalues.sum()                # eigenvalues sum to 10 (the trace)
    pd.DataFrame({"eigenvalue": eigenvalues, "share_of_variance": share,
                  "cumulative_share": share.cumsum()},
                 index=[f"PC{k + 1}" for k in range(len(eigenvalues))]
                 ).to_csv(RESULTS / "pca_eigenvalues.csv", float_format="%.4f")
    loadings = pd.DataFrame(eigenvectors[:, :3], index=TICKERS, columns=["PC1", "PC2", "PC3"])
    loadings.to_csv(RESULTS / "pca_loadings.csv", float_format="%.4f")
    print("eigenvalues:", np.round(eigenvalues, 3))
    print("share of variance:", np.round(share, 3))
    print(loadings.round(3).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(1, len(eigenvalues) + 1)
    left.bar(x, share * 100, color=BLUE, width=0.62)
    left.plot(x, share.cumsum() * 100, color=INK_SOFT, marker="o", markersize=4, linewidth=1.5)
    left.text(x[-1], 96, "cumulative", ha="right", va="top", color=INK_SOFT, fontsize=9)
    for xi, s in zip(x[:3], share[:3]):
        left.text(xi + 0.42, s * 100 - 0.5, f"{s * 100:.0f}%", ha="left", va="top", fontsize=9, color=INK)
    left.set_xticks(x)
    left.set_xlabel("principal component (eigenvector)")
    left.set_ylabel("% of total variance explained")
    left.set_ylim(0, 105)
    left.grid(axis="x", visible=False)
    left.set_title("Three factors carry 70% of the risk")

    width = 0.38
    positions = np.arange(len(TICKERS))
    right.bar(positions - width / 2, loadings["PC1"], width, color=BLUE, label="PC1  (market / growth factor)")
    right.bar(positions + width / 2, loadings["PC2"], width, color=ORANGE, label="PC2  (quantum stocks vs. the rest)")
    right.axhline(0, color="#c3c2b7", linewidth=0.8)
    right.set_xticks(positions, TICKERS, fontsize=9)
    right.set_ylabel("loading (weight in the eigenvector)")
    right.grid(axis="x", visible=False)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    right.set_title("What the first two factors are made of")
    fig.tight_layout()
    save_figure(fig, "fig2_pca")
    plt.close(fig)


if __name__ == "__main__":
    main()
