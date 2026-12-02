"""
Parameter sensitivity study for Tabu Search (Task 7): tabu tenure.

The tenure is the number of iterations a reversed move stays forbidden.
It is drawn randomly from a range [min, max] in every iteration.
Several ranges are compared on the same instance with the same seeds and
the same time budget; only the tenure changes.

Usage (from the project folder):
    python run_tenure_study.py
    python run_tenure_study.py --quick       # 2 seeds, 5 s: checks that everything works

Outputs:
    results/tenure_study.csv
    figures/tenure_study.png

Written with AI assistance (Claude), see Appendix B.
"""

import argparse
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.parser import parse_instance
from src.clarke_wright import clarke_wright_repaired
from src.validator import evaluate_solution
from src.tabu_search import tabu_search


# ==========================================
# SETTINGS
# ==========================================

INSTANCE_FILE = "A-n60-k9.vrp"

# (min tenure, max tenure)
TENURE_RANGES = [
    (1, 3),
    (4, 6),
    (7, 13),
    (15, 25),
    (30, 50),
]

SEEDS = [1, 2, 3, 4, 5]
TIME_LIMIT = 30.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = SEEDS[:2] if args.quick else SEEDS
    time_limit = 5.0 if args.quick else TIME_LIMIT

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    instance = parse_instance("data/benchmarks/" + INSTANCE_FILE)
    start_solution = clarke_wright_repaired(instance)
    bks = instance.bks

    rows = []
    labels, means, lows, highs = [], [], [], []

    print("Instance:", instance.name, "| BKS:", bks,
          "| seeds:", seeds, "| time:", time_limit, "s")

    for low, high in TENURE_RANGES:
        values = []

        for seed in seeds:
            solution, stats = tabu_search(
                instance, start_solution,
                time_limit=time_limit,
                min_tenure=low, max_tenure=high,
                seed=seed
            )
            assert evaluate_solution(instance, solution.routes).feasible

            # Use the gap if a BKS is known, otherwise the cost itself.
            value = (100.0 * (solution.cost - bks) / bks) if bks else solution.cost
            values.append(value)
            rows.append([instance.name, low, high, seed, solution.cost,
                         round(value, 4), stats["iterations"]])

        label = str(low) + "-" + str(high)
        labels.append(label)
        means.append(statistics.mean(values))
        lows.append(min(values))
        highs.append(max(values))

        print(f"  tenure {label:>6}: mean {means[-1]:.2f}"
              f" | best {lows[-1]:.2f} | worst {highs[-1]:.2f}")

    # ---------- CSV ----------
    with open("results/tenure_study.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["instance", "min_tenure", "max_tenure", "seed",
                         "cost", "gap_percent" if bks else "cost_value",
                         "iterations"])
        writer.writerows(rows)

    # ---------- Plot: mean with best-worst range ----------
    x = list(range(len(labels)))
    errors = [
        [m - lo for m, lo in zip(means, lows)],
        [hi - m for m, hi in zip(means, highs)],
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(x, means, yerr=errors, fmt="o-", capsize=5, color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Tabu tenure range (iterations)")
    ax.set_ylabel("Gap to BKS (%)" if bks else "Cost")
    ax.set_title("Tabu Search: tenure sensitivity on " + instance.name +
                 f" ({len(seeds)} seeds, {time_limit:g} s each)\n"
                 "points = mean, bars = best and worst run")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/tenure_study.png", dpi=150)

    print("Saved results/tenure_study.csv and figures/tenure_study.png")


if __name__ == "__main__":
    main()
