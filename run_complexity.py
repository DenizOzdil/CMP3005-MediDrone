"""
Task 6: empirical validation of the complexity of Tabu Search.

Theory (n = number of customers, R = number of routes, L = longest route):
  - relocate: every customer to every position      -> about n * (n + R) = O(n^2) moves
  - swap:     every pair of customers in two routes -> about n^2 / 2      = O(n^2) moves
  - 2-opt:    every segment inside every route      -> sum of L_r^2 <= n * L
  - every move is evaluated with delta evaluation in O(1)
  => one Tabu Search iteration costs O(n^2).
  Without delta evaluation every move needs a full re-evaluation of the
  solution, which costs O(n), so one scan of the neighbourhood is O(n^3).

Experiment:
  For random instances of growing size n (same generator, fixed seed):
    1) average time of one Tabu Search iteration,
    2) time to scan all relocate moves with delta evaluation,
    3) time to scan the same moves with full re-evaluation.
  On a log-log plot a running time c * n^p is a straight line with slope p,
  so the slope is estimated with a least-squares fit on (log n, log time).

Usage (from the project folder):
    python run_complexity.py
    python run_complexity.py --quick

Outputs:
    results/complexity.csv
    figures/complexity_loglog.png

Written with AI assistance (Claude), see Appendix B.
"""

import argparse
import csv
import math
import os
import random
import statistics
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.instance import Instance
from src.validator import evaluate_solution, calculate_total_cost
from src.tabu_search import tabu_search, relocate_delta, _neighbourhood


# ==========================================
# SETTINGS
# ==========================================

SIZES = [25, 50, 100, 200, 400]
FULL_EVAL_SIZES = [25, 50, 100, 200]   # full re-evaluation is too slow beyond this
TS_TIME = 5.0                           # seconds of Tabu Search per size
CAPACITY = 100
GENERATOR_SEED = 2026


# ==========================================
# RANDOM INSTANCES
# ==========================================

def random_instance(n, seed):
    """Uniform random customers in a 100 x 100 square, depot in the centre,
    integer demands in [1, 30], capacity 100, rounded Euclidean distances."""
    rng = random.Random(seed)

    coordinates = [(50.0, 50.0)] + [
        (rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)
    ]
    demands = [0] + [rng.randint(1, 30) for _ in range(n)]

    distances = [
        [float(int(math.dist(a, b) + 0.5)) for b in coordinates]
        for a in coordinates
    ]

    # Generous fleet: the measurement is about speed, not about feasibility.
    vehicle_limit = math.ceil(sum(demands) / CAPACITY) + 3

    return Instance(
        name="random-n" + str(n),
        n=n,
        coordinates=coordinates,
        demands=demands,
        capacity=CAPACITY,
        vehicle_limit=vehicle_limit,
        distances=distances
    )


def sweep_solution(instance):
    """Simple capacity-feasible start: customers sorted by angle around the
    depot and cut into routes when the capacity is reached."""
    x0, y0 = instance.coordinates[0]
    order = sorted(
        range(1, instance.n + 1),
        key=lambda c: math.atan2(instance.coordinates[c][1] - y0,
                                 instance.coordinates[c][0] - x0)
    )

    routes, route, load = [], [], 0
    for customer in order:
        if load + instance.demands[customer] > instance.capacity:
            routes.append(route)
            route, load = [], 0
        route.append(customer)
        load += instance.demands[customer]
    routes.append(route)

    return evaluate_solution(instance, routes)


# ==========================================
# MEASUREMENTS
# ==========================================

def relocate_moves(routes):
    """All relocate moves between different routes."""
    for from_route in range(len(routes)):
        for from_pos in range(len(routes[from_route])):
            for to_route in range(len(routes)):
                if to_route == from_route:
                    continue
                for to_pos in range(len(routes[to_route]) + 1):
                    yield from_route, from_pos, to_route, to_pos


def scan_with_delta(instance, routes):
    start = perf_counter()
    count = 0
    for move in relocate_moves(routes):
        relocate_delta(instance, routes, *move)
        count += 1
    return perf_counter() - start, count


def scan_with_full_evaluation(instance, routes):
    start = perf_counter()
    count = 0
    old_cost = calculate_total_cost(instance, routes)
    for from_route, from_pos, to_route, to_pos in relocate_moves(routes):
        new_routes = [route.copy() for route in routes]
        customer = new_routes[from_route].pop(from_pos)
        new_routes[to_route].insert(to_pos, customer)
        calculate_total_cost(instance, new_routes) - old_cost
        count += 1
    return perf_counter() - start, count


def best_of(repeats, scan, instance, routes):
    """Run a scan several times and keep the fastest run
    (the usual way to reduce noise in time measurements)."""
    results = [scan(instance, routes) for _ in range(repeats)]
    return min(results)


def slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    result = statistics.linear_regression(
        [math.log(x) for x in xs], [math.log(y) for y in ys]
    )
    return result.slope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    sizes = SIZES[:3] if args.quick else SIZES
    full_sizes = [n for n in FULL_EVAL_SIZES if n in sizes]
    ts_time = 1.0 if args.quick else TS_TIME

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    rows = []
    ts_points, delta_points, full_points = [], [], []

    for n in sizes:
        instance = random_instance(n, GENERATOR_SEED + n)
        start_solution = sweep_solution(instance)
        routes = start_solution.routes

        # Size of the complete neighbourhood (all three move types).
        neighbourhood_size = sum(
            1 for _ in _neighbourhood(
                instance, routes, start_solution.route_loads,
                ("relocate", "swap", "2opt"), intra_improving_only=False
            )
        )

        # 1) Time per Tabu Search iteration.
        _, stats = tabu_search(instance, start_solution,
                               time_limit=ts_time, seed=1)
        per_iteration = stats["time"] / max(1, stats["iterations"])
        ts_points.append((n, per_iteration))

        # 2) and 3) Scanning all relocate moves.
        delta_time, moves = best_of(5, scan_with_delta, instance, routes)
        delta_points.append((n, delta_time))

        full_time = None
        if n in full_sizes:
            full_time, _ = best_of(3, scan_with_full_evaluation, instance, routes)
            full_points.append((n, full_time))

        speedup = (full_time / delta_time) if full_time else None

        rows.append([
            n, len(routes), neighbourhood_size, stats["iterations"],
            per_iteration, moves, delta_time, full_time, speedup
        ])

        print(f"n = {n:4d} | routes {len(routes):3d} | neighbourhood {neighbourhood_size:7d}"
              f" | {per_iteration * 1000:9.2f} ms / TS iteration"
              f" | relocate scan: delta {delta_time * 1000:8.2f} ms"
              + (f", full {full_time * 1000:10.2f} ms, {speedup:6.1f}x faster"
                 if full_time else ""))

    # ---------- Slopes ----------
    ts_slope = slope(*zip(*ts_points))
    delta_slope = slope(*zip(*delta_points))
    full_slope = slope(*zip(*full_points)) if len(full_points) >= 2 else None

    print("-" * 60)
    print(f"Slope, time per TS iteration:          {ts_slope:.2f}  (theory: 2)")
    print(f"Slope, relocate scan with delta:       {delta_slope:.2f}  (theory: 2)")
    if full_slope is not None:
        print(f"Slope, relocate scan with full eval.:  {full_slope:.2f}  (theory: 3)")

    # ---------- CSV ----------
    with open("results/complexity.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "n", "routes", "neighbourhood_size", "ts_iterations",
            "seconds_per_ts_iteration", "relocate_moves",
            "relocate_scan_delta_s", "relocate_scan_full_s", "speedup"
        ])
        writer.writerows(rows)
        writer.writerow([])
        writer.writerow(["slope_ts_iteration", round(ts_slope, 3)])
        writer.writerow(["slope_scan_delta", round(delta_slope, 3)])
        if full_slope is not None:
            writer.writerow(["slope_scan_full", round(full_slope, 3)])

    # ---------- Log-log plot ----------
    fig, ax = plt.subplots(figsize=(7.5, 5))

    def draw(points, label, marker, color):
        xs, ys = zip(*points)
        ax.loglog(xs, ys, marker=marker, color=color, label=label)

    draw(ts_points, f"Tabu Search iteration (slope {ts_slope:.2f})", "o", "#1f77b4")
    draw(delta_points, f"Relocate scan, delta O(1) (slope {delta_slope:.2f})", "s", "#2ca02c")
    if full_slope is not None:
        draw(full_points, f"Relocate scan, full re-evaluation (slope {full_slope:.2f})",
             "^", "#d62728")

    # Reference lines with slope 2 and 3 through the first delta point.
    x0, y0 = delta_points[0]
    xs = [n for n, _ in delta_points]
    ax.loglog(xs, [y0 * (x / x0) ** 2 for x in xs], ":", color="gray",
              label="reference slope 2")
    if full_points:
        fx0, fy0 = full_points[0]
        fxs = [n for n, _ in full_points]
        ax.loglog(fxs, [fy0 * (x / fx0) ** 3 for x in fxs], "--", color="gray",
                  label="reference slope 3")

    ax.set_xlabel("Number of customers n (log scale)")
    ax.set_ylabel("Time in seconds (log scale)")
    ax.set_title("Tabu Search: measured running time vs. n")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/complexity_loglog.png", dpi=150)

    print("Saved results/complexity.csv and figures/complexity_loglog.png")


if __name__ == "__main__":
    main()
