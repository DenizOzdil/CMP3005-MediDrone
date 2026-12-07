"""
Task 7: compare GA and Tabu Search (TS).

Run from the repository root, after both algorithms wrote their results:

    results/ga/ga_runs.csv, results/ga/ga_convergence.csv
    results/ts/ts_runs.csv, results/ts/ts_convergence.csv   (same columns)

    python compare_ga_ts.py

Output in results/comparison/:
    comparison.csv                     best / mean / std / gap / hits / wins / p per instance and algorithm
    comparison.md                      the same table in Markdown (paste into the report)
    convergence_GA_vs_TS.png           best cost over time, 4 larger instances in one figure
    convergence_GA_vs_TS_<instance>.png  the same, one file per instance
    final_gaps_GA_vs_TS.png            final result of every run (one dot per seed)

How runs are compared: GA and TS used the same seeds (4686..4695) and the same
time limit, so run "seed s of GA" is paired with "seed s of TS".
Wins = number of seeds where one algorithm found a strictly lower cost.
p = exact two-sided Wilcoxon signed-rank test on the 10 pairs (bonus).
"""

import csv
import itertools
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results") / "comparison"
COLORS = {"GA": "#257de0", "TS": "#f47230"}            # blue / orange (colour-blind safe pair)
CONVERGENCE_INSTANCES = ["A-n45-k6", "A-n60-k9", "A-n80-k10", "MediDrone-4686"]
EPS = 1e-6


# ---------------------------------------------------------------- reading

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def runs_of(rows, instance):
    """Runs of one instance, sorted by seed."""
    return sorted([r for r in rows if r["instance"] == instance], key=lambda r: int(r["seed"]))


def reference_of(runs):
    """Optimum / BKS of the instance, or None (MediDrone has no reference)."""
    value = runs[0]["reference"]
    return float(value) if value not in ("", "None") else None


# ---------------------------------------------------------------- statistics

def wilcoxon_signed_rank(xs, ys):
    """Exact two-sided Wilcoxon signed-rank test for paired samples. Returns (W, p).
    Pairs with no difference are dropped, ties get average ranks.
    'Exact' = we try all 2^m sign patterns; fine for m <= 20 (we have 10)."""
    diffs = [x - y for x, y in zip(xs, ys) if abs(x - y) > EPS]
    m = len(diffs)
    if m == 0:
        return 0.0, 1.0
    # rank the absolute differences (equal values share the average rank)
    order = sorted(range(m), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) < EPS:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, diffs) if d < 0)
    w = min(w_plus, w_minus)
    # p = share of all sign patterns whose statistic is at least as extreme as ours
    extreme = 0
    for signs in itertools.product([0, 1], repeat=m):
        s = sum(r for r, take in zip(ranks, signs) if take)
        if min(s, sum(ranks) - s) <= w + EPS:
            extreme += 1
    return w, extreme / 2 ** m


def summary(runs, reference, best_known):
    """One table row (as a dict) for one algorithm on one instance."""
    feasible = [r for r in runs if r["feasible"] == "True"]
    costs = [float(r["cost"]) for r in feasible]
    base = reference if reference else best_known     # MediDrone: gap to best found by either
    return {
        "runs": len(runs),
        "feasible": len(feasible),
        "best": min(costs),
        "mean": statistics.mean(costs),
        "std": statistics.pstdev(costs),
        "best_gap": 100 * (min(costs) - base) / base,
        "mean_gap": 100 * (statistics.mean(costs) - base) / base,
        "hits": sum(1 for c in costs if abs(c - base) < EPS),
        "iterations": statistics.mean(int(r["generations"]) for r in runs),
        "runtime": statistics.mean(float(r["runtime_s"]) for r in runs),
    }


# ---------------------------------------------------------------- plots

def best_at(points, t):
    """Best cost of one run at time t (points = [(seconds, best_cost)], sorted)."""
    best = points[0][1]
    for seconds, cost in points:
        if seconds <= t:
            best = cost
    return best


def draw_convergence(ax, instance, conv, base):
    """One line per seed (thin) and the median over seeds (thick), for GA and TS.
    y = % above the reference, x = time on a log scale (TS improves in the first
    second, GA keeps improving for the whole minute; a log axis shows both)."""
    t_min = 1e-3
    for algorithm, rows in conv.items():
        seeds = sorted({r["seed"] for r in rows if r["instance"] == instance})
        runs = []
        for seed in seeds:
            pts = [(max(float(r["seconds"]), t_min), 100 * (float(r["best_cost"]) - base) / base)
                   for r in rows if r["instance"] == instance and r["seed"] == seed]
            pts.sort()
            runs.append(pts)
            ax.step([p[0] for p in pts], [p[1] for p in pts], where="post",
                    color=COLORS[algorithm], alpha=0.25, linewidth=1)
        if not runs:
            continue
        end = max(p[-1][0] for p in runs)
        grid = [t_min * (end / t_min) ** (k / 200) for k in range(201)]
        median = [statistics.median(best_at(pts, t) for pts in runs) for t in grid]
        ax.plot(grid, median, color=COLORS[algorithm], linewidth=2.2,
                label=f"{algorithm} (median of {len(runs)} seeds)")
    ax.axhline(0, color="#8a8a8a", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_title(instance)
    ax.set_xlabel("time (s, log scale)")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_final_gaps(table, ga, ts):
    """Every run as one dot: where did each seed end? (x = instance, y = gap %)."""
    instances = list(table)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, name in enumerate(instances):
        base = table[name]["base"]
        for algorithm, rows, shift in [("GA", ga, -0.18), ("TS", ts, 0.18)]:
            gaps = [100 * (float(r["cost"]) - base) / base for r in runs_of(rows, name)]
            xs = [i + shift + 0.012 * (k - 4.5) for k in range(len(gaps))]   # small spread
            ax.scatter(xs, gaps, s=28, color=COLORS[algorithm], edgecolor="white",
                       linewidth=0.8, zorder=3, label=algorithm if i == 0 else None)
            ax.hlines(statistics.mean(gaps), i + shift - 0.12, i + shift + 0.12,
                      color="#333333", linewidth=1.5, zorder=4)
    ax.set_xticks(range(len(instances)), instances, rotation=20)
    ax.set_ylabel("gap to reference (%)")
    ax.set_title("Final cost of every run (dot = one seed, bar = mean)\n"
                 "MediDrone: gap to the best cost found by either algorithm")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "final_gaps_GA_vs_TS.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ga = read_csv("results/ga/ga_runs.csv")
    ts = read_csv("results/ts/ts_runs.csv")
    OUT.mkdir(parents=True, exist_ok=True)

    table = {}                                   # instance -> {"GA": row, "TS": row, ...}
    for name in dict.fromkeys(r["instance"] for r in ga):
        ga_runs, ts_runs = runs_of(ga, name), runs_of(ts, name)
        if not ts_runs:
            print(f"{name}: no TS runs, skipped")
            continue
        reference = reference_of(ga_runs)
        best_known = min(float(r["cost"]) for r in ga_runs + ts_runs)

        # pair the runs by seed
        ts_cost = {r["seed"]: float(r["cost"]) for r in ts_runs}
        pairs = [(float(r["cost"]), ts_cost[r["seed"]]) for r in ga_runs if r["seed"] in ts_cost]
        w, p = wilcoxon_signed_rank([a for a, b in pairs], [b for a, b in pairs])
        table[name] = {
            "reference": reference,
            "base": reference if reference else best_known,
            "GA": summary(ga_runs, reference, best_known),
            "TS": summary(ts_runs, reference, best_known),
            "GA_wins": sum(a < b - EPS for a, b in pairs),
            "TS_wins": sum(b < a - EPS for a, b in pairs),
            "ties": sum(abs(a - b) <= EPS for a, b in pairs),
            "p": p,
        }

    # ---- comparison.csv
    with open(OUT / "comparison.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["instance", "algorithm", "runs", "feasible_runs", "best", "mean", "std",
                      "reference", "best_gap_percent", "mean_gap_percent", "reference_hits",
                      "mean_iterations", "mean_runtime_s", "wins", "ties", "wilcoxon_p"])
        for name, t in table.items():
            for alg in ("GA", "TS"):
                s = t[alg]
                out.writerow([name, alg, s["runs"], s["feasible"], round(s["best"], 2),
                              round(s["mean"], 2), round(s["std"], 2), t["reference"] or "",
                              round(s["best_gap"], 2), round(s["mean_gap"], 2),
                              f"{s['hits']}/{s['runs']}", round(s["iterations"]),
                              round(s["runtime"], 3), t[f"{alg}_wins"], t["ties"], round(t["p"], 4)])

    # ---- comparison.md
    lines = ["| Instance | Ref. | Alg. | Best | Mean | Std | Best gap % | Mean gap % | Hits | Wins | p |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, t in table.items():
        ref = f"{t['reference']:.2f}" if t["reference"] else "–"
        for alg in ("GA", "TS"):
            s = t[alg]
            lines.append(f"| {name} | {ref} | {alg} | {s['best']:.2f} | {s['mean']:.2f} | "
                         f"{s['std']:.2f} | {s['best_gap']:.2f} | {s['mean_gap']:.2f} | "
                         f"{s['hits']}/{s['runs']} | {t[alg + '_wins']} | {t['p']:.4f} |")
    lines.append("")
    lines.append("Gap = 100·(cost − ref)/ref. MediDrone has no reference: its gap and hits are "
                 "measured against the best cost found by either algorithm. Wins = seeds where "
                 "the algorithm was strictly better (the rest are ties). p = exact two-sided "
                 "Wilcoxon signed-rank test on the 10 seed pairs (p < 0.05 = significant).")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- print a short summary
    print(f"{'instance':16} {'GA mean':>10} {'TS mean':>10} {'GA wins':>8} {'TS wins':>8} {'p':>7}")
    for name, t in table.items():
        print(f"{name:16} {t['GA']['mean']:10.2f} {t['TS']['mean']:10.2f} "
              f"{t['GA_wins']:8} {t['TS_wins']:8} {t['p']:7.4f}")

    # ---- plots
    plot_final_gaps(table, ga, ts)
    conv = {"GA": read_csv("results/ga/ga_convergence.csv"),
            "TS": read_csv("results/ts/ts_convergence.csv")}
    names = [n for n in CONVERGENCE_INSTANCES if n in table]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, name in zip(axes.flat, names):
        draw_convergence(ax, name, conv, table[name]["base"])
        ax.set_ylabel("% above reference" if table[name]["reference"] else "% above best found")
    axes.flat[0].legend(frameon=False)
    fig.suptitle("GA vs TS: best cost over time (same seeds, same time limit)")
    fig.tight_layout()
    fig.savefig(OUT / "convergence_GA_vs_TS.png", dpi=150)
    plt.close(fig)

    for name in names:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        draw_convergence(ax, name, conv, table[name]["base"])
        ax.set_ylabel("% above reference" if table[name]["reference"] else "% above best found")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"convergence_GA_vs_TS_{name}.png", dpi=150)
        plt.close(fig)

    print("saved to", OUT)


if __name__ == "__main__":
    main()
