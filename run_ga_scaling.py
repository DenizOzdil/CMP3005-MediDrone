"""
Task 6: measure how the GA's running time grows with n and compare with theory.
Run from the repository root:   python run_ga_scaling.py

Random MediDrone-like instances (uniform customers in 1000 x 1000, demand 1..30,
Q = 100, K = ceil(total demand / Q) + 1) for n = 25 ... 800.
For each n we measure (average over several repetitions):
    - one call of split          (no fleet limit)   theory O(n * L)
    - one call of split_with_fleet                   theory O(K * n * L)
    - one GA generation without local search         theory O(P * K * n * L)
L = max customers per route is about Q / mean demand = 6.5, a constant here,
and K grows like n, so we expect slopes of about 1, 2 and 2 on a log-log plot.

Output: results/ga/scaling.csv and results/ga/scaling_loglog.png
"""

import csv
import math
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_ga_experiments import OUT
from src.genetic_algorithm import run_ga
from src.instance import Instance
from src.split import split, split_with_fleet

SIZES = [25, 50, 100, 200, 400, 800]
GENERATIONS = 5


def random_instance(n, seed):
    rng = random.Random(seed)
    coordinates = [(500.0, 500.0)] + [(rng.uniform(0, 1000), rng.uniform(0, 1000))
                                      for _ in range(n)]
    demands = [0] + [rng.randint(1, 30) for _ in range(n)]
    capacity = 100
    vehicle_limit = math.ceil(sum(demands) / capacity) + 1
    distances = [[math.dist(a, b) for b in coordinates] for a in coordinates]
    return Instance(f"random-{n}", n, coordinates, demands, capacity, vehicle_limit, distances)


def average_time(function, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - start) / repeats


def slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return (sum((a - mx) * (b - my) for a, b in zip(lx, ly))
            / sum((a - mx) ** 2 for a in lx))


def main():
    rows = []
    for n in SIZES:
        instance = random_instance(n, seed=4686 + n)
        tour = list(range(1, n + 1))
        random.Random(n).shuffle(tour)
        repeats = max(3, 3000 // n)

        t_split = average_time(lambda: split(instance, tour), repeats)
        t_fleet = average_time(lambda: split_with_fleet(instance, tour), repeats)
        result = run_ga(instance, seed=4686, max_generations=GENERATIONS, ls_rate=0.0)
        t_generation = result["seconds"] / GENERATIONS
        rows.append([n, instance.vehicle_limit, t_split, t_fleet, t_generation])
        print(f"n = {n:4}  K = {instance.vehicle_limit:3}  split {t_split * 1000:8.3f} ms  "
              f"split_with_fleet {t_fleet * 1000:8.3f} ms  generation {t_generation * 1000:9.2f} ms")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "K", "split_s", "split_with_fleet_s", "generation_s"])
        w.writerows(rows)

    ns = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    for column, label, marker in [(2, "split (no fleet limit)", "o"),
                                  (3, "split_with_fleet", "s"),
                                  (4, "one GA generation (P = 50, no LS)", "^")]:
        ys = [r[column] for r in rows]
        b = slope(ns, ys)
        ax.loglog(ns, ys, marker=marker, label=f"{label}: slope {b:.2f}")
        print(f"{label}: slope {b:.2f}")
    ax.set_xlabel("number of customers n (log)")
    ax.set_ylabel("time in seconds (log)")
    ax.set_title("Measured running time vs n (log-log)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "scaling_loglog.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
