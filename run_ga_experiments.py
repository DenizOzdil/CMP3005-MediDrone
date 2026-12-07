"""
GA experiments for Task 7.  Run from the repository root:

    python run_ga_experiments.py              # full protocol (about 40 minutes)
    python run_ga_experiments.py --quick      # 2 seeds, short budgets, to check that it works

For every instance: 10 runs with seeds 4686 ... 4695, same time budget as Tabu Search.
Outputs in results/ga/:
    ga_runs.csv           one row per run
    ga_summary.csv        best / mean / std / gap / optimum hits per instance
    ga_convergence.csv    best cost over time for every run
    convergence_<instance>.png
    routes_<instance>.png (best run)
Solver timing covers only genetic_algorithm(); loading and plotting are not timed.
"""

import argparse
import csv
import json
import math
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # save PNG files, no window
import matplotlib.pyplot as plt

from src.clarke_wright import clarke_wright_repaired
from src.genetic_algorithm import LS_RATE, clarke_wright_tour, nearest_neighbor_tour, run_ga
from src.medidrone_generator import BOSPHORUS_X, get_side, load_medidrone_instance
from src.parser import parse_instance
from src.tiny_generator import load_tiny_instance
from src.validator import evaluate_solution

TEAM_SEED = 4686
OUT = Path("results") / "ga"
GA_PARAMS = dict(pop_size=25, crossover_rate=0.9, mutation_rate=0.2,
                 mutation="inversion", elite_count=2, ls_rate=LS_RATE)

# (name, file, budget in seconds). Budgets: 30 s up to 50 customers, 60 s above
# (handover suggestion). Tiny instances get 2 s: the GA finds the optimum in < 0.2 s.
INSTANCES = [
    ("Tiny-7-4693", "data/tiny/Tiny-7-4693.json", 2),
    ("Tiny-8-4694", "data/tiny/Tiny-8-4694.json", 2),
    ("Tiny-9-4695", "data/tiny/Tiny-9-4695.json", 2),
    ("A-n32-k5", "data/benchmarks/A-n32-k5.vrp", 30),
    ("A-n45-k6", "data/benchmarks/A-n45-k6.vrp", 30),
    ("A-n60-k9", "data/benchmarks/A-n60-k9.vrp", 60),
    ("A-n80-k10", "data/benchmarks/A-n80-k10.vrp", 60),
    ("MediDrone-4686", "data/medidrone/MediDrone-4686.json", 60),
]


def load(path):
    if "tiny" in path:
        return load_tiny_instance(path)
    if "medidrone" in path:
        return load_medidrone_instance(path)
    return parse_instance(path)


def reference_cost(instance):
    """Known optimum (tiny), BKS (benchmarks) or None (MediDrone)."""
    if instance.name.startswith("Tiny"):
        with open("results/tiny_optimal_solutions.json") as f:
            return json.load(f)[instance.name]["optimal_cost"]
    return instance.bks


def one_run(job):
    """Run the GA once. Returns a dict with everything we want to save."""
    name, path, budget, seed = job
    instance = load(path)
    start_tours = [clarke_wright_tour(instance), nearest_neighbor_tour(instance)]

    start = time.perf_counter()
    result = run_ga(instance, seed, time_limit=budget, max_generations=math.inf,
                    initial_tours=start_tours, **GA_PARAMS)
    solution = evaluate_solution(instance, result["routes"])   # shared validator
    seconds = time.perf_counter() - start

    return {"instance": name, "seed": seed, "budget": budget, "solution": solution,
            "seconds": seconds, "generations": result["generations"],
            "history": result["history"]}


def crossings(instance, routes):
    """MediDrone only: (routes that cross the Bosphorus, total crossing edges).
    An edge crosses when its two ends are on different sides (depot included)."""
    if not instance.name.startswith("MediDrone"):
        return None, None
    crossing_routes, crossing_edges = 0, 0
    for route in routes:
        path = [0] + route + [0]
        edges = sum(1 for a, b in zip(path, path[1:])
                    if get_side(instance.coordinates[a]) != get_side(instance.coordinates[b]))
        crossing_edges += edges
        crossing_routes += edges > 0
    return crossing_routes, crossing_edges


def gap(cost, reference):
    if reference is None or not math.isfinite(cost):
        return None
    return 100 * (cost - reference) / reference


# ------------------------------------------------------------------ plots

def plot_convergence(name, runs, cw_cost, reference):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run in runs:
        times = [t for t, g, f in run["history"]]
        costs = [f for t, g, f in run["history"]]
        ax.step(times, costs, where="post", linewidth=1, alpha=0.7)
    ax.axhline(cw_cost, color="gray", linestyle="--", label=f"Clarke-Wright {cw_cost:.2f}")
    if reference is not None:
        ax.axhline(reference, color="black", linestyle=":", label=f"reference {reference:.2f}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best cost")
    ax.set_title(f"GA convergence on {name} ({len(runs)} seeds)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"convergence_{name}.png", dpi=150)
    plt.close(fig)


def plot_routes(name, instance, solution):
    fig, ax = plt.subplots(figsize=(7, 7))
    xs = [x for x, y in instance.coordinates]
    if name.startswith("MediDrone"):
        ax.axvline(BOSPHORUS_X, color="tab:blue", alpha=0.3, linewidth=6, label="Bosphorus")
    for route in solution.routes:
        path = [0] + route + [0]
        ax.plot([instance.coordinates[i][0] for i in path],
                [instance.coordinates[i][1] for i in path], marker="o", markersize=3, linewidth=1.2)
    ax.plot(*instance.coordinates[0], marker="s", color="black", markersize=10, label="depot")
    ax.set_title(f"{name}: best GA solution, cost {solution.cost:.2f}, "
                 f"{len(solution.routes)} drones")
    ax.set_aspect("equal")
    ax.set_xlim(min(xs) - 5, max(xs) + 5)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"routes_{name}.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="2 seeds, 5 s budgets")
    parser.add_argument("--workers", type=int, default=1,
                        help="runs in parallel (1 = fair timing, the safe default)")
    args = parser.parse_args()

    seeds = [TEAM_SEED + k for k in range(2 if args.quick else 10)]
    jobs = [(name, path, min(budget, 5) if args.quick else budget, seed)
            for name, path, budget in INSTANCES if Path(path).exists()
            for seed in seeds]
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"{len(jobs)} runs, {args.workers} worker(s)")
    with Pool(args.workers) as pool:
        all_runs = pool.map(one_run, jobs)

    run_rows, summary_rows, convergence_rows = [], [], []
    for name, path, _ in INSTANCES:
        runs = [r for r in all_runs if r["instance"] == name]
        if not runs:
            print(f"{name}: file not found, skipped")
            continue
        instance = load(path)
        reference = reference_cost(instance)
        cw_cost = clarke_wright_repaired(instance).cost

        for r in runs:
            s = r["solution"]
            cross_routes, cross_edges = crossings(instance, s.routes)
            run_rows.append([name, "GA", r["seed"], r["budget"], json.dumps(GA_PARAMS),
                             s.cost, s.feasible, len(s.routes), round(r["seconds"], 3),
                             r["generations"], reference, gap(s.cost, reference),
                             reference is not None and abs(s.cost - reference) < 1e-6,
                             cross_routes, cross_edges, json.dumps(s.routes)])
            for t, g, f in r["history"]:
                convergence_rows.append([name, r["seed"], round(t, 4), g, f])

        feasible = [r for r in runs if r["solution"].feasible]
        costs = [r["solution"].cost for r in feasible]
        best = min(feasible, key=lambda r: r["solution"].cost)
        hits = sum(1 for c in costs if reference is not None and abs(c - reference) < 1e-6)
        summary_rows.append([
            name, instance.n, instance.vehicle_limit, len(runs), len(feasible),
            min(costs), statistics.mean(costs), statistics.pstdev(costs),
            reference, gap(min(costs), reference), gap(statistics.mean(costs), reference),
            hits if reference is not None else None, cw_cost,
            100 * (cw_cost - min(costs)) / cw_cost,
            statistics.mean(r["seconds"] for r in runs)])

        plot_convergence(name, runs, cw_cost, reference)
        plot_routes(name, instance, best["solution"])
        print(f"{name}: best {min(costs):.2f}, mean {statistics.mean(costs):.2f}, "
              f"reference {reference}, CW {cw_cost:.2f}")

    with open(OUT / "ga_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "algorithm", "seed", "time_limit_s", "params", "cost",
                    "feasible", "vehicles", "runtime_s", "generations", "reference",
                    "gap_percent", "hit_reference", "bosphorus_crossing_routes",
                    "bosphorus_crossing_edges", "routes"])
        w.writerows(run_rows)
    with open(OUT / "ga_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "n", "K", "runs", "feasible_runs", "best", "mean", "std",
                    "reference", "best_gap_percent", "mean_gap_percent", "optimum_hits",
                    "cw_cost", "best_improvement_vs_cw_percent", "mean_runtime_s"])
        w.writerows(summary_rows)
    with open(OUT / "ga_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "seed", "seconds", "generation", "best_cost"])
        w.writerows(convergence_rows)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
