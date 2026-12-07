"""
TS side of the joint GA-TS comparison (Task 7), in the format agreed with
the GA side (TS_ortak_format.md), so that compare_ga_ts.py can read it:

    results/ts/ts_runs.csv          one row per run
    results/ts/ts_convergence.csv   one row per improvement + one at the end

Protocol (same as the GA):
  - 10 runs per instance, seeds 4686 ... 4695
  - wall-clock limit per run: tiny instances 2 s, n <= 50 30 s, n > 50 60 s
    (Clarke-Wright start included in the measured solver time)
  - every solution checked with evaluate_solution(instance, routes)
  - reference: tiny -> results/tiny_optimal_solutions.json (optimal_cost),
               benchmarks -> instance.bks, MediDrone -> none
  - one run at a time

Usage (from the project folder):
    python run_ts_experiments.py                  # full run, about 41 minutes
    python run_ts_experiments.py --quick          # 1 seed, 1 s per run: checks that everything works
    python run_ts_experiments.py --only A-n32-k5 Tiny-7-4693

Written with AI assistance (Claude), see Appendix B.
"""

import argparse
import csv
import json
import os
import platform
from time import perf_counter

from src.parser import parse_instance
from src.clarke_wright import clarke_wright_repaired
from src.validator import evaluate_solution
from src.tabu_search import tabu_search, ALL_MOVES


# ==========================================
# SETTINGS (agreed with the GA side)
# ==========================================

SEEDS = list(range(4686, 4696))          # 4686 ... 4695

# (instance.name, kind, file)
INSTANCES = [
    ("Tiny-7-4693", "tiny", "data/tiny/Tiny-7-4693.json"),
    ("Tiny-8-4694", "tiny", "data/tiny/Tiny-8-4694.json"),
    ("Tiny-9-4695", "tiny", "data/tiny/Tiny-9-4695.json"),
    ("A-n32-k5", "benchmark", "data/benchmarks/A-n32-k5.vrp"),
    ("A-n45-k6", "benchmark", "data/benchmarks/A-n45-k6.vrp"),
    ("A-n60-k9", "benchmark", "data/benchmarks/A-n60-k9.vrp"),
    ("A-n80-k10", "benchmark", "data/benchmarks/A-n80-k10.vrp"),
    ("MediDrone-4686", "medidrone", "data/medidrone/MediDrone-4686.json"),
]

# Same side rule as src/medidrone_generator.py:
# x < 500 European side, x >= 500 Asian side.
BOSPHORUS_X = 500

TS_PARAMS = {
    "min_tenure": 15,
    "max_tenure": 25,
    "moves": list(ALL_MOVES),
    "intra_improving_only": True,
    "start": "clarke_wright_repaired",
}

OUT_FOLDER = os.path.join("results", "ts")
TINY_OPTIMA_FILE = os.path.join("results", "tiny_optimal_solutions.json")

RUN_COLUMNS = [
    "instance", "algorithm", "seed", "time_limit_s", "params", "cost",
    "feasible", "vehicles", "runtime_s", "generations", "reference",
    "gap_percent", "hit_reference", "bosphorus_crossing_routes",
    "bosphorus_crossing_edges", "routes",
]
CONVERGENCE_COLUMNS = ["instance", "seed", "seconds", "generation", "best_cost"]


def time_limit(kind, instance):
    if kind == "tiny":
        return 2.0
    return 30.0 if instance.n <= 50 else 60.0


# ==========================================
# LOADING THE INSTANCES
# ==========================================

def load_instance(kind, path):
    """Load one instance with the team's own loaders."""
    if kind == "benchmark":
        return parse_instance(path)

    if kind == "tiny":
        from src.tiny_generator import load_tiny_instance
        return load_tiny_instance(path)

    if kind == "medidrone":
        from src.medidrone_generator import load_medidrone_instance
        return load_medidrone_instance(path)

    raise ValueError("Unknown instance kind: " + kind)


def load_tiny_optima():
    """Map tiny instance name -> optimal cost, from
    results/tiny_optimal_solutions.json ({name: {"optimal_cost": ...}})."""
    with open(TINY_OPTIMA_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return {name: float(entry["optimal_cost"]) for name, entry in data.items()}


def reference_for(kind, instance, tiny_optima):
    if kind == "tiny":
        return tiny_optima[instance.name]
    if kind == "benchmark":
        return instance.bks
    return None                       # MediDrone: no reference


# ==========================================
# BOSPHORUS CROSSINGS (MediDrone only)
# ==========================================

def bosphorus_crossings(instance, routes):
    """Count edges whose ends lie on different sides of x = 500,
    including the edges from and back to the depot.
    Returns (routes with at least one crossing, crossing edges)."""
    def side(node):
        return instance.coordinates[node][0] >= BOSPHORUS_X

    crossing_routes = 0
    crossing_edges = 0
    for route in routes:
        stops = [0] + list(route) + [0]
        crossings = sum(
            1 for a, b in zip(stops, stops[1:]) if side(a) != side(b)
        )
        crossing_edges += crossings
        if crossings > 0:
            crossing_routes += 1
    return crossing_routes, crossing_edges


# ==========================================
# MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="1 seed and 1 s per run")
    parser.add_argument("--only", nargs="*", default=None,
                        help="instance names, e.g. A-n32-k5 Tiny-7-4693")
    args = parser.parse_args()

    seeds = SEEDS[:1] if args.quick else SEEDS
    selected = [row for row in INSTANCES
                if not args.only or row[0] in args.only]

    os.makedirs(OUT_FOLDER, exist_ok=True)
    with open(os.path.join(OUT_FOLDER, "hardware.txt"), "w", encoding="utf-8") as f:
        f.write("Platform: " + platform.platform() + "\n")
        f.write("Processor: " + platform.processor() + "\n")
        f.write("Python: " + platform.python_version() + "\n")

    tiny_optima = load_tiny_optima()
    params_text = json.dumps(TS_PARAMS)

    runs_file = open(os.path.join(OUT_FOLDER, "ts_runs.csv"), "w",
                     newline="", encoding="utf-8")
    conv_file = open(os.path.join(OUT_FOLDER, "ts_convergence.csv"), "w",
                     newline="", encoding="utf-8")
    runs = csv.writer(runs_file)
    conv = csv.writer(conv_file)
    runs.writerow(RUN_COLUMNS)
    conv.writerow(CONVERGENCE_COLUMNS)

    for name, kind, path in selected:
        instance = load_instance(kind, path)
        assert instance.name == name, (
            "Expected " + name + " but the file holds " + instance.name
        )
        reference = reference_for(kind, instance, tiny_optima)
        budget = 1.0 if args.quick else time_limit(kind, instance)

        print("=" * 60)
        print(name, "| n =", instance.n, "| time limit", budget, "s",
              "| reference", reference)

        for seed in seeds:

            # ---------- one run: CW start + Tabu Search ----------
            start = perf_counter()
            start_solution = clarke_wright_repaired(instance)
            cw_time = perf_counter() - start

            solution, stats = tabu_search(
                instance, start_solution,
                time_limit=max(0.0, budget - cw_time),
                min_tenure=TS_PARAMS["min_tenure"],
                max_tenure=TS_PARAMS["max_tenure"],
                seed=seed,
                moves=ALL_MOVES,
                intra_improving_only=TS_PARAMS["intra_improving_only"],
            )
            runtime = perf_counter() - start

            # ---------- independent check ----------
            checked = evaluate_solution(instance, solution.routes)

            gap = ""
            hit = ""
            if reference is not None:
                gap = round(100.0 * (checked.cost - reference) / reference, 4)
                hit = abs(checked.cost - reference) <= 1e-6

            crossing_routes, crossing_edges = "", ""
            if kind == "medidrone":
                crossing_routes, crossing_edges = bosphorus_crossings(
                    instance, checked.routes
                )

            runs.writerow([
                name, "TS", seed, budget, params_text, checked.cost,
                checked.feasible, len(checked.routes), round(runtime, 4),
                stats["iterations"],
                "" if reference is None else reference,
                gap, hit, crossing_routes, crossing_edges,
                json.dumps(checked.routes),
            ])

            # ---------- convergence: every improvement + the end ----------
            for (seconds, best_cost), iteration in zip(
                stats["history"], stats["history_iterations"]
            ):
                conv.writerow([name, seed, round(cw_time + seconds, 4),
                               iteration, best_cost])
            conv.writerow([name, seed, round(runtime, 4),
                           stats["iterations"], checked.cost])

            # Save after every run, so nothing is lost if it is interrupted.
            runs_file.flush()
            conv_file.flush()

            text = "  seed " + str(seed) + " | cost " + str(checked.cost)
            if gap != "":
                text += " | gap " + str(round(gap, 2)) + "%"
            if kind == "medidrone":
                text += " | crossing routes " + str(crossing_routes)
            text += " | feasible " + str(checked.feasible)
            print(text)

    runs_file.close()
    conv_file.close()
    print("=" * 60)
    print("Written:", os.path.join(OUT_FOLDER, "ts_runs.csv"), "and",
          os.path.join(OUT_FOLDER, "ts_convergence.csv"))


if __name__ == "__main__":
    main()
