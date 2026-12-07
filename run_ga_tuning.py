"""
Small parameter study for the GA (Task 7).  Run from the repository root:

    python run_ga_tuning.py --workers 3

One factor at a time, starting from the default
(pop_size 50, crossover_rate 0.9, mutation_rate 0.2, ls_rate 0.2):
    pop_size       : 25, 50, 100
    crossover_rate : 0.6, 0.9, 1.0
    mutation_rate  : 0.05, 0.2, 0.5
    ls_rate        : 0.0, 0.1, 0.2, 0.5, 1.0
5 seeds per setting, same time budget as the main experiments.
Output: results/ga/ga_tuning.csv and results/ga/tuning_<instance>.png
"""

import argparse
import csv
import math
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_ga_experiments import OUT, load
from src.genetic_algorithm import clarke_wright_tour, nearest_neighbor_tour, run_ga
from src.validator import evaluate_solution

SEEDS = [4686 + k for k in range(5)]
INSTANCES = [
    ("A-n45-k6", "data/benchmarks/A-n45-k6.vrp", 30),
    ("MediDrone-4686", "data/medidrone/MediDrone-4686.json", 60),
]
DEFAULT = dict(pop_size=50, crossover_rate=0.9, mutation_rate=0.2, ls_rate=0.2)
STUDY = {
    "pop_size": [25, 50, 100],
    "crossover_rate": [0.6, 0.9, 1.0],
    "mutation_rate": [0.05, 0.2, 0.5],
    "ls_rate": [0.0, 0.1, 0.2, 0.5, 1.0],
}
# every setting = the default with ONE parameter changed (the default itself only once)
SETTINGS = [DEFAULT]
for param, values in STUDY.items():
    for value in values:
        if value != DEFAULT[param]:
            SETTINGS.append({**DEFAULT, param: value})


def one_run(job):
    name, path, budget, params, seed = job
    instance = load(path)
    start_tours = [clarke_wright_tour(instance), nearest_neighbor_tour(instance)]
    start = time.perf_counter()
    result = run_ga(instance, seed, time_limit=budget, max_generations=math.inf,
                    initial_tours=start_tours, **params)
    solution = evaluate_solution(instance, result["routes"])
    return [name, params["pop_size"], params["crossover_rate"], params["mutation_rate"],
            params["ls_rate"], seed, solution.cost, solution.feasible,
            round(time.perf_counter() - start, 3), result["generations"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    jobs = [(name, path, budget, params, seed)
            for name, path, budget in INSTANCES
            for params in SETTINGS
            for seed in SEEDS]
    print(len(jobs), "runs")
    with Pool(args.workers) as pool:
        rows = pool.map(one_run, jobs)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ga_tuning.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "pop_size", "crossover_rate", "mutation_rate", "ls_rate",
                    "seed", "cost", "feasible",
                    "runtime_s", "generations"])
        w.writerows(rows)

    # one plot per instance: 4 small panels, one per parameter
    for name, _, _ in INSTANCES:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
        for ax, (param, values) in zip(axes, STUDY.items()):
            means, stds = [], []
            for value in values:
                params = {**DEFAULT, param: value}
                costs = [r[6] for r in rows if r[0] == name and
                         (r[1], r[2], r[3], r[4]) == (params["pop_size"], params["crossover_rate"],
                                                      params["mutation_rate"], params["ls_rate"])]
                means.append(statistics.mean(costs))
                stds.append(statistics.pstdev(costs))
                print(f"{name}  {param} = {value}:  mean {means[-1]:.2f}  best {min(costs):.2f}")
            colors = ["#e76f51" if v == DEFAULT[param] else "#2a9d8f" for v in values]
            ax.bar([str(v) for v in values], means, yerr=stds, capsize=4, color=colors)
            ax.set_xlabel(param)
        axes[0].set_ylabel("mean cost (5 seeds)")
        low = min(r[6] for r in rows if r[0] == name)
        high = max(r[6] for r in rows if r[0] == name)
        axes[0].set_ylim(low - 0.05 * (high - low) - 1, high + 0.05 * (high - low) + 1)
        fig.suptitle(f"GA parameter study on {name} (orange = starting setting)")
        fig.tight_layout()
        fig.savefig(OUT / f"tuning_{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
