"""
Experiments of Task 7: fair comparison of the algorithms.

Protocol:
  - every stochastic algorithm runs 10 times per instance (seeds 1..10),
  - all algorithms get the same wall-clock budget per instance
    (30 s for n <= 50, 60 s for larger n),
  - every returned solution is checked by the shared validator,
  - the gap to the best-known solution (BKS) is reported:
        gap (%) = 100 * (cost - BKS) / BKS
  - Clarke-Wright (deterministic) is run once as the baseline.

Usage (from the project folder):
    python run_experiments.py                 # full experiment
    python run_experiments.py --quick         # 1 seed, 5 s: checks that everything works
    python run_experiments.py --algorithms TS --instances A-n32-k5.vrp

Outputs (folder results/):
    raw_results.csv      one row per run
    convergence.csv      best cost over time for every run
    summary_results.csv  best / mean / std / gap per instance and algorithm
    hardware.txt         computer used (the report must mention it)

Written with AI assistance (Claude), see Appendix B.
"""

import argparse
import csv
import os
import platform
import statistics
from time import perf_counter

from src.parser import parse_instance
from src.clarke_wright import clarke_wright_repaired
from src.validator import evaluate_solution
from src.tabu_search import tabu_search


# ==========================================
# SETTINGS
# ==========================================

BENCHMARK_FILES = [
    "A-n32-k5.vrp",
    "A-n45-k6.vrp",
    "A-n60-k9.vrp",
    "A-n80-k10.vrp"
]

SEEDS = list(range(1, 11))

RESULTS_FOLDER = "results"


def time_budget(instance):
    """Same budget for every algorithm on the same instance."""
    return 30.0 if instance.n <= 50 else 60.0


# ==========================================
# ALGORITHMS
# ==========================================
# Every algorithm is called the same way:
#     run(instance, start_solution, time_limit, seed) -> (Solution, stats)
# stats must contain "iterations" and "history" = [(seconds, best cost), ...]

def run_tabu_search(instance, start_solution, time_limit, seed):
    return tabu_search(
        instance,
        start_solution,
        time_limit=time_limit,
        seed=seed
    )


ALGORITHMS = {
    "TS": run_tabu_search,
}

# When the Genetic Algorithm is ready, add it here, for example:
#
#   from src.genetic_algorithm import genetic_algorithm
#
#   def run_genetic_algorithm(instance, start_solution, time_limit, seed):
#       return genetic_algorithm(instance, time_limit=time_limit, seed=seed)
#
#   ALGORITHMS["GA"] = run_genetic_algorithm


# ==========================================
# HELPERS
# ==========================================

def gap_percent(cost, bks):
    if bks is None:
        return None
    return 100.0 * (cost - bks) / bks


def write_hardware_info():
    path = os.path.join(RESULTS_FOLDER, "hardware.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write("Platform: " + platform.platform() + "\n")
        file.write("Processor: " + platform.processor() + "\n")
        file.write("Machine: " + platform.machine() + "\n")
        file.write("Python: " + platform.python_version() + "\n")


def open_csv(name, header):
    """Create a CSV file with its header and return (file, writer)."""
    path = os.path.join(RESULTS_FOLDER, name)
    file = open(path, "w", newline="", encoding="utf-8")
    writer = csv.writer(file)
    writer.writerow(header)
    return file, writer


def check_solution(instance, solution):
    """Independent feasibility check of a returned solution."""
    checked = evaluate_solution(instance, solution.routes)
    assert checked.feasible, instance.name + ": infeasible solution returned"
    assert abs(checked.cost - solution.cost) < 1e-6, (
        instance.name + ": reported cost differs from the validator"
    )
    return checked


# ==========================================
# MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="1 seed and 5 seconds per run")
    parser.add_argument("--algorithms", nargs="*", default=None,
                        help="names from ALGORITHMS, e.g. TS GA")
    parser.add_argument("--instances", nargs="*", default=None,
                        help="benchmark file names")
    args = parser.parse_args()

    algorithms = args.algorithms or list(ALGORITHMS)
    instances = args.instances or BENCHMARK_FILES
    seeds = [1] if args.quick else SEEDS

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    write_hardware_info()

    raw_file, raw = open_csv("raw_results.csv", [
        "instance", "n", "algorithm", "seed", "time_limit_s",
        "cost", "bks", "gap_percent", "feasible", "vehicles",
        "vehicle_limit", "iterations", "runtime_s", "time_to_best_s"
    ])
    conv_file, conv = open_csv("convergence.csv", [
        "instance", "algorithm", "seed", "seconds", "best_cost"
    ])

    # results[(instance name, algorithm)] = list of (cost, runtime)
    results = {}
    bks_of = {}

    for filename in instances:

        instance = parse_instance("data/benchmarks/" + filename)
        bks_of[instance.name] = instance.bks
        budget = 5.0 if args.quick else time_budget(instance)

        # ---------- Clarke-Wright baseline (deterministic, once) ----------
        start = perf_counter()
        start_solution = clarke_wright_repaired(instance)
        cw_time = perf_counter() - start
        check_solution(instance, start_solution)

        raw.writerow([
            instance.name, instance.n, "CW", "", "",
            start_solution.cost, instance.bks,
            gap_percent(start_solution.cost, instance.bks),
            start_solution.feasible, len(start_solution.routes),
            instance.vehicle_limit, "", round(cw_time, 4), ""
        ])
        results[(instance.name, "CW")] = [(start_solution.cost, cw_time)]

        print("=" * 60)
        print(instance.name, "| n =", instance.n,
              "| budget =", budget, "s | CW cost =", start_solution.cost)

        # ---------- Stochastic algorithms ----------
        for name in algorithms:
            run = ALGORITHMS[name]

            for seed in seeds:
                solution, stats = run(instance, start_solution, budget, seed)
                check_solution(instance, solution)

                history = stats["history"]
                time_to_best = history[-1][0] if history else ""
                runtime = stats.get("time", budget)

                raw.writerow([
                    instance.name, instance.n, name, seed, budget,
                    solution.cost, instance.bks,
                    gap_percent(solution.cost, instance.bks),
                    solution.feasible, len(solution.routes),
                    instance.vehicle_limit, stats.get("iterations", ""),
                    round(runtime, 4), round(time_to_best, 4)
                ])
                for seconds, best_cost in history:
                    conv.writerow([instance.name, name, seed,
                                   round(seconds, 4), best_cost])

                # Save to disk after every run, so nothing is lost
                # if the experiment is interrupted.
                raw_file.flush()
                conv_file.flush()

                results.setdefault((instance.name, name), []).append(
                    (solution.cost, runtime)
                )

                gap = gap_percent(solution.cost, instance.bks)
                gap_text = "" if gap is None else " | gap " + str(round(gap, 2)) + "%"
                print("  " + name, "seed", seed, "| cost", solution.cost,
                      gap_text, "| iterations", stats.get("iterations", ""))

    raw_file.close()
    conv_file.close()

    # ---------- Summary table ----------
    summary_file, summary = open_csv("summary_results.csv", [
        "instance", "algorithm", "runs", "best", "mean", "std",
        "bks", "best_gap_percent", "mean_gap_percent", "mean_runtime_s"
    ])

    print("=" * 60)
    print("SUMMARY")
    print("instance     algorithm  best      mean      std     gap(best)  gap(mean)")

    for (instance_name, name), runs in results.items():
        costs = [cost for cost, runtime in runs]
        runtimes = [runtime for cost, runtime in runs]

        best = min(costs)
        mean = statistics.mean(costs)
        std = statistics.stdev(costs) if len(costs) > 1 else 0.0
        bks = bks_of[instance_name]
        best_gap = gap_percent(best, bks)
        mean_gap = gap_percent(mean, bks)

        summary.writerow([
            instance_name, name, len(costs), best, round(mean, 2),
            round(std, 2), bks,
            None if best_gap is None else round(best_gap, 2),
            None if mean_gap is None else round(mean_gap, 2),
            round(statistics.mean(runtimes), 4)
        ])

        print(f"{instance_name:12s} {name:9s} {best:9.1f} {mean:9.1f} {std:7.2f}"
              f"  {'' if best_gap is None else round(best_gap, 2):>8}"
              f"  {'' if mean_gap is None else round(mean_gap, 2):>8}")

    summary_file.close()
    print("=" * 60)
    print("Results written to the", RESULTS_FOLDER, "folder.")


if __name__ == "__main__":
    main()
