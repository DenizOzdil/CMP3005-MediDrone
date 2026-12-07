"""
Plots for Task 7, made from the files written by run_experiments.py.

  figures/convergence_<instance>.png
      best cost over time for every algorithm
      (line = mean over the seeds, band = best and worst seed),
      with the Clarke-Wright cost and the BKS as reference lines.

  figures/gap_boxplot.png
      distribution of the gap to the BKS over the seeds,
      per instance and algorithm.

Usage (from the project folder, after run_experiments.py):
    python make_plots.py

Written with AI assistance (Claude), see Appendix B.
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_FOLDER = "results"
FIGURES_FOLDER = "figures"
GRID_POINTS = 300


def read_csv(name):
    with open(os.path.join(RESULTS_FOLDER, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def best_cost_at(history, t):
    """Best cost found at time t (history is sorted by time)."""
    value = history[0][1]
    for seconds, cost in history:
        if seconds <= t:
            value = cost
        else:
            break
    return value


def main():
    os.makedirs(FIGURES_FOLDER, exist_ok=True)

    raw = read_csv("raw_results.csv")
    convergence = read_csv("convergence.csv")

    # Reference values per instance.
    cw_cost, bks, budget = {}, {}, {}
    gaps = defaultdict(list)          # (instance, algorithm) -> gaps
    algorithms = []

    for row in raw:
        name = row["instance"]
        if row["bks"] not in ("", "None"):
            bks[name] = float(row["bks"])
        if row["algorithm"] == "CW":
            cw_cost[name] = float(row["cost"])
            continue
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])
        budget[name] = float(row["time_limit_s"])
        if row["gap_percent"] not in ("", "None"):
            gaps[(name, row["algorithm"])].append(float(row["gap_percent"]))

    # history[(instance, algorithm)][seed] = [(seconds, best cost), ...]
    history = defaultdict(lambda: defaultdict(list))
    for row in convergence:
        key = (row["instance"], row["algorithm"])
        history[key][row["seed"]].append(
            (float(row["seconds"]), float(row["best_cost"]))
        )

    instances = list(dict.fromkeys(row["instance"] for row in raw))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    # ---------- Convergence curves ----------
    for name in instances:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        end = budget.get(name, 1.0)
        grid = [end * k / (GRID_POINTS - 1) for k in range(GRID_POINTS)]

        for index, algorithm in enumerate(algorithms):
            runs = history.get((name, algorithm))
            if not runs:
                continue
            curves = [[best_cost_at(sorted(h), t) for t in grid]
                      for h in runs.values()]
            mean = [sum(values) / len(values) for values in zip(*curves)]
            low = [min(values) for values in zip(*curves)]
            high = [max(values) for values in zip(*curves)]

            color = colors[index % len(colors)]
            ax.plot(grid, mean, color=color,
                    label=f"{algorithm} (mean of {len(curves)} seeds)")
            ax.fill_between(grid, low, high, color=color, alpha=0.15)

        if name in cw_cost:
            ax.axhline(cw_cost[name], color="gray", linestyle=":",
                       label=f"Clarke-Wright ({cw_cost[name]:g})")
        if name in bks:
            ax.axhline(bks[name], color="black", linestyle="--",
                       label=f"BKS ({bks[name]:g})")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Best cost found")
        ax.set_title("Convergence on " + name)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = os.path.join(FIGURES_FOLDER, "convergence_" + name + ".png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("Saved", path)

    # ---------- Gap box plot ----------
    if gaps:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.8 / max(1, len(algorithms))
        handles = []

        for index, algorithm in enumerate(algorithms):
            data, positions = [], []
            for k, name in enumerate(instances):
                if (name, algorithm) in gaps:
                    data.append(gaps[(name, algorithm)])
                    positions.append(k + (index - (len(algorithms) - 1) / 2) * width)
            if not data:
                continue
            color = colors[index % len(colors)]
            box = ax.boxplot(data, positions=positions, widths=width * 0.9,
                             patch_artist=True)
            for patch in box["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.4)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.4,
                                         label=algorithm))

        ax.set_xticks(range(len(instances)))
        ax.set_xticklabels(instances)
        ax.set_ylabel("Gap to BKS (%)")
        ax.set_title("Gap over the seeds per instance")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(handles=handles)
        fig.tight_layout()
        path = os.path.join(FIGURES_FOLDER, "gap_boxplot.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("Saved", path)


if __name__ == "__main__":
    main()
