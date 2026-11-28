"""Draws the Monte Carlo figure of the paper from results/curves.json (written by run_simulation.py).

  python plot_figure.py

(a) share of the pours with the strength below the threshold at notification and at post-tensioning
    (lines: base case; shaded: range of the base and nine alternative cases);
(b) delay of the notification caused by the margin (median and interquartile range, base case), with the
    delay expected for a constant rate of strength gain;
(c) working days gained over all the pours against the 4- and 5-day rules (median, 10-90%).
Writes results/fig_montecarlo.png and .pdf
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, RED, GREY = "#2E75B6", "#C00000", "#808080"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 0.7, "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
    "legend.framealpha": 1.0, "mathtext.fontset": "stix", "pdf.fonttype": 42})


def main(results_dir=os.path.join(HERE, "results")):
    with open(os.path.join(results_dir, "curves.json")) as f:
        C = json.load(f)
    K = np.array(C["k"])

    # three panels of 4:3 (width:height) in a figure 7 in wide
    width, wspace, left, right, bottom, top = 7.0, 0.42, 0.595, 0.105, 0.66, 0.22
    panel_w = (width - left - right) / (3 + 2 * wspace)
    height = bottom + panel_w * 3 / 4 + top
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(1, 3, left=left / width, right=1 - right / width, bottom=bottom / height,
                            top=1 - top / height, wspace=wspace)
    ax1, ax2, ax3 = (fig.add_subplot(grid[0, i]) for i in range(3))

    # (a) strength below the threshold
    n, p = C["below_notification"], C["below_pt"]
    ax1.fill_between(K, n["low"], n["high"], color=BLUE, alpha=0.25, lw=0)
    ax1.fill_between(K, p["low"], p["high"], color=RED, alpha=0.18, lw=0)
    ax1.plot(K, n["base"], color=BLUE, lw=1.3, label="At notification")
    ax1.plot(K, p["base"], color=RED, lw=1.3, ls=(0, (4, 2)), label="At post-tensioning")
    ax1.set_ylim(0, 70)
    ax1.yaxis.set_major_locator(MultipleLocator(10))
    ax1.set_xlabel(r"Margin factor $k$ (margin = $k\sigma$)")
    ax1.set_ylabel("Strength below threshold (%)")
    ax1.legend(loc="upper right", fontsize=6.8, handlelength=2.0, borderpad=0.35, labelspacing=0.25)

    # (b) delay of the notification
    d = C["delay"]
    iqr = ax2.fill_between(K, d["q25"], d["q75"], color=BLUE, alpha=0.25, lw=0)
    median, = ax2.plot(K, d["median"], color=BLUE, lw=1.3)
    constant = [ax2.plot(K, K * C["sigma"] / rate, color=GREY, lw=0.8)[0] for rate in C["rates"]][0]   # margin / rate
    ax2.set_ylim(0, 6)
    ax2.yaxis.set_major_locator(MultipleLocator(2))
    ax2.set_xlabel("Margin factor $k$")
    ax2.set_ylabel("Delay of notification (days)")
    ax2.legend([median, iqr, constant], ["Median", "Interquartile range", "Constant rate"], loc="upper left", fontsize=6.6, handlelength=2.0, borderpad=0.35, labelspacing=0.25)

    # (c) working days gained
    marked = np.isin(np.round(K, 2), [0, 0.5, 1.0, 1.5, 2.0])
    for key, colour, marker, label in (("gain4", BLUE, "o", "4-day rule"), ("gain5", RED, "s", "5-day rule")):
        g = C[key]
        median = np.array(g["median"])
        ax3.fill_between(K, g["p10"], g["p90"], color=colour, alpha=0.2, lw=0)
        ax3.plot(K, median, color=colour, lw=1.2)
        ax3.plot(K[marked], median[marked], ls="none", marker=marker, ms=5, mfc="white", mec=colour, mew=1.2,
                 label=label, clip_on=False, zorder=5)
    ax3.set_ylim(0, 20)
    ax3.yaxis.set_major_locator(MultipleLocator(5))
    ax3.set_xlabel("Margin factor $k$")
    ax3.set_ylabel("Working days gained (23 pours)")
    ax3.legend(loc="upper right", fontsize=6.8, handlelength=1.6, borderpad=0.35, labelspacing=0.25)

    for ax, letter in zip((ax1, ax2, ax3), "abc"):
        ax.set_xlim(0, 2)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, box.y0 - 0.47 / height, f"({letter})", ha="center", va="top", fontsize=9)

    path = os.path.join(results_dir, "fig_montecarlo")
    fig.savefig(path + ".png", dpi=600)
    fig.savefig(path + ".pdf")
    print(f"Figure written to {path}.png and .pdf")


if __name__ == "__main__":
    main()
