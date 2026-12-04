"""
Tests for the Genetic Algorithm (Task 4).  Run from the repository root:
    python test_genetic_algorithm.py

1. Operators: children are always valid permutations.
2. decode: a tour that does not fit into K routes gets a penalty.
3. Same seed -> same result.
4. Local search: never makes a solution worse or infeasible.
5. Official tiny instances: GA result is compared with the exact solver.
6. Entry point genetic_algorithm(): feasible Solution, respects the time limit,
   never worse than Clarke-Wright (because CW is in the first population).
"""

import random
import time
from pathlib import Path

from src.clarke_wright import clarke_wright_repaired
from src.exact_solver import solve_exact_cvrp
from src.genetic_algorithm import decode, genetic_algorithm, run_ga
from src.genetic_operators import (binary_tournament, insertion_mutation,
                                   inversion_mutation, order_crossover,
                                   swap_mutation)
from src.instance import Instance
from src.local_search import local_search
from src.parser import parse_instance
from src.split import split
from src.validator import evaluate_solution
from src.tiny_generator import TINY_INSTANCE_SIZES, load_tiny_instance

TEAM_SEED = 4686
SEEDS = [TEAM_SEED + k for k in range(10)]


def is_permutation_of(child, parent):
    return sorted(child) == sorted(parent)


# ---------------------------------------------------------------- operators

def test_ox_hand_example():
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    p2 = [9, 3, 7, 8, 2, 6, 5, 1, 4]
    # Keep p1[3..5] = 4 5 6. Then read p2 from position 6: 5 1 4 9 3 7 8 2 6,
    # skip 5, 4, 6 -> 1 9 3 7 8 2, and write them from position 6 with wrap-around.
    child = order_crossover(p1, p2, random.Random(0), cut1=3, cut2=5)
    assert child == [7, 8, 2, 4, 5, 6, 1, 9, 3], child
    print("OX hand example:", child)


def test_operators_keep_permutation():
    rng = random.Random(TEAM_SEED)
    for _ in range(2000):
        n = rng.randint(1, 12)
        p1 = list(range(1, n + 1))
        p2 = p1[:]
        rng.shuffle(p1)
        rng.shuffle(p2)
        p1_copy, p2_copy = p1[:], p2[:]
        for child in (order_crossover(p1, p2, rng), swap_mutation(p1, rng),
                      inversion_mutation(p1, rng), insertion_mutation(p1, rng)):
            assert is_permutation_of(child, p1)
        assert p1 == p1_copy and p2 == p2_copy, "parents must not change"
    print("operators always return a valid permutation: OK")


def test_ox_keeps_middle_segment():
    rng = random.Random(TEAM_SEED)
    for _ in range(500):
        n = rng.randint(2, 12)
        p1 = list(range(1, n + 1))
        p2 = p1[:]
        rng.shuffle(p1)
        rng.shuffle(p2)
        a, b = sorted(rng.sample(range(n), 2))
        child = order_crossover(p1, p2, rng, a, b)
        assert child[a:b + 1] == p1[a:b + 1]
    print("OX keeps parent1's middle part: OK")


def test_tournament_prefers_better():
    rng = random.Random(TEAM_SEED)
    population = [[1], [2]]
    fitness = [5, 9]
    wins = sum(binary_tournament(population, fitness, rng) == [1] for _ in range(4000))
    # [1] loses only if both draws pick [2]: probability 1/4  -> ~3000 wins
    assert 2800 < wins < 3200, wins
    print("tournament picks the better one ~75% of the time:", wins, "/ 4000")


# ---------------------------------------------------------------- whole GA

def load_tiny(n):
    return load_tiny_instance(f"data/tiny/Tiny-{n}-{TEAM_SEED + n}.json")


def test_decode_penalty_when_too_few_vehicles():
    tiny = load_tiny(7)
    one_vehicle = Instance(tiny.name, tiny.n, tiny.coordinates, tiny.demands,
                           tiny.capacity, 1, tiny.distances)   # 1 drone cannot carry 39 units
    fitness, routes, feasible = decode(one_vehicle, list(range(1, tiny.n + 1)))
    assert not feasible and fitness >= 10000 and len(routes) > 1
    print("infeasible tour gets a penalty: OK")


def test_local_search_never_worse():
    """Random tours on the official tiny instances: after local search every
    customer is still served once, capacity holds, and the cost did not go up."""
    rng = random.Random(TEAM_SEED)
    for n in TINY_INSTANCE_SIZES:
        inst = load_tiny(n)
        for _ in range(200):
            tour = list(range(1, n + 1))
            rng.shuffle(tour)
            cost_before, routes = split(inst, tour)
            better = local_search(inst, routes)
            after = evaluate_solution(inst, better)
            served = sorted(c for route in better for c in route)
            assert served == list(range(1, n + 1))
            assert all(load <= inst.capacity for load in after.route_loads)
            assert len(better) <= len(routes)
            assert after.cost <= cost_before + 1e-9
    print("local search never makes a solution worse: OK")


def test_same_seed_same_result():
    inst = load_tiny(8)
    a = run_ga(inst, seed=TEAM_SEED, pop_size=20, max_generations=50)
    b = run_ga(inst, seed=TEAM_SEED, pop_size=20, max_generations=50)
    assert a["cost"] == b["cost"] and a["tour"] == b["tour"]
    print("same seed gives the same result: OK")


def test_official_tiny_instances():
    """10 seeds per tiny instance; compare with the exact solver."""
    for n in TINY_INSTANCE_SIZES:
        inst = load_tiny(n)
        optimum = solve_exact_cvrp(inst).cost
        hits = 0
        for seed in SEEDS:
            solution = genetic_algorithm(inst, seed, time_limit_seconds=0.5)
            assert solution.feasible
            assert solution.cost >= optimum - 1e-6        # can never beat the optimum
            if abs(solution.cost - optimum) < 1e-6:
                hits += 1
        print(f"{inst.name}: optimum {optimum:.8f}, GA hit it {hits}/{len(SEEDS)}")
        assert hits >= 8


def test_entry_point_on_benchmark():
    path = Path("data/benchmarks/A-n32-k5.vrp")
    if not path.exists():
        print("A-n32-k5.vrp not found, benchmark test skipped")
        return
    inst = parse_instance(str(path))
    start = time.perf_counter()
    solution = genetic_algorithm(inst, TEAM_SEED, time_limit_seconds=3)
    seconds = time.perf_counter() - start
    cw_cost = clarke_wright_repaired(inst).cost
    assert solution.feasible
    assert len(solution.routes) <= inst.vehicle_limit
    assert solution.cost <= cw_cost
    assert seconds < 3 + 2            # time limit + a little for setup (CW, last decode)
    print(f"A-n32-k5: GA {solution.cost} vs CW {cw_cost} (BKS {inst.bks}), {seconds:.1f} s")


if __name__ == "__main__":
    test_ox_hand_example()
    test_operators_keep_permutation()
    test_ox_keeps_middle_segment()
    test_tournament_prefers_better()
    test_decode_penalty_when_too_few_vehicles()
    test_local_search_never_worse()
    test_same_seed_same_result()
    test_official_tiny_instances()
    test_entry_point_on_benchmark()
    print("ALL TESTS PASSED")
