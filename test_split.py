"""
Tests for split.py.  Run with:   python test_split.py

We compare the DP against a brute force that tries every possible set of
cut points (2^(n-1) ways to cut a tour of n customers).
"""

import itertools
import math
import random

from src.instance import Instance
from src.split import split, split_with_fleet
from src.validator import calculate_route_cost as route_cost
from src.validator import calculate_route_load as route_load


def make_instance(name, demands, capacity, vehicle_limit, distances):
    """Small helper: coordinates are not used by Split, only the distance matrix."""
    n = len(demands) - 1
    return Instance(name, n, [(0, 0)] * (n + 1), demands, capacity, vehicle_limit, distances)


def euclidean_matrix(coords):
    """Distances rounded to the nearest integer, like CVRPLIB."""
    return [[int(math.dist(a, b) + 0.5) for b in coords] for a in coords]


def brute_force_split(instance, tour, max_routes=None):
    """Try every way to cut the tour. Return the best (cost, routes)."""
    n = len(tour)
    best_cost = math.inf
    best_routes = []
    # Between tour[p-1] and tour[p] (p = 1..n-1) we can cut or not cut.
    for cuts in itertools.product([False, True], repeat=n - 1):
        routes = []
        start = 0
        for p in range(1, n):
            if cuts[p - 1]:
                routes.append(tour[start:p])
                start = p
        routes.append(tour[start:n])

        if max_routes is not None and len(routes) > max_routes:
            continue
        if any(route_load(instance, r) > instance.capacity for r in routes):
            continue
        cost = sum(route_cost(instance, r) for r in routes)
        if cost < best_cost:
            best_cost = cost
            best_routes = routes
    return best_cost, best_routes


def check_routes(instance, tour, cost, routes, max_routes=None):
    """The returned routes must be a valid split of the tour with the right cost."""
    flat = [c for r in routes for c in r]
    assert flat == tour, "routes must keep the tour order and cover every customer"
    for r in routes:
        assert route_load(instance, r) <= instance.capacity, "capacity violated"
    if max_routes is not None:
        assert len(routes) <= max_routes, "too many routes"
    assert abs(sum(route_cost(instance, r) for r in routes) - cost) < 1e-9


def worked_example():
    """4 customers, demand 4 each, Q = 8 (so at most 2 customers per route).
    Singleton routes 0-i-0 cost 20, 22, 24, 26.
    Pair routes 0-1-2-0 = 25, 0-2-3-0 = 30, 0-3-4-0 = 28.
    Best split: [1,2] + [3,4] = 25 + 28 = 53."""
    dist = [
        #  0   1   2   3   4
        [0, 10, 11, 12, 13],   # 0 (depot)
        [10, 0, 4, 9, 9],      # 1
        [11, 4, 0, 7, 9],      # 2
        [12, 9, 7, 0, 3],      # 3
        [13, 9, 9, 3, 0],      # 4
    ]
    return make_instance("worked_example", [0, 4, 4, 4, 4], 8, 2, dist)


def test_worked_example():
    inst = worked_example()
    tour = [1, 2, 3, 4]
    cost, routes = split(inst, tour)
    assert cost == 53, cost
    assert routes == [[1, 2], [3, 4]], routes
    print("worked example (unlimited fleet):", cost, routes)


def test_worked_example_fleet():
    inst = worked_example()
    tour = [1, 2, 3, 4]
    assert split_with_fleet(inst, tour, 2) == (53, [[1, 2], [3, 4]])
    # Total demand 16 > Q = 8, so one route can never be enough.
    assert split_with_fleet(inst, tour, 1) == (math.inf, [])
    print("worked example (fleet K=2): 53, K=1: infeasible")


def test_fleet_limit_changes_answer():
    """Customers far from each other: without a limit every customer gets its own
    route; with K = 2 the DP must merge them, which costs more."""
    dist = [
        [0, 1, 1, 1],
        [1, 0, 10, 10],
        [1, 10, 0, 10],
        [1, 10, 10, 0],
    ]
    inst = make_instance("far_apart", [0, 1, 1, 1], 10, 2, dist)
    tour = [1, 2, 3]
    assert split(inst, tour) == (6, [[1], [2], [3]])
    cost, routes = split_with_fleet(inst, tour, 2)
    assert len(routes) == 2 and cost == brute_force_split(inst, tour, 2)[0] == 14
    print("fleet limit test:", cost, routes)


def random_instance(rng, n, capacity):
    coords = [(rng.randint(0, 100), rng.randint(0, 100)) for _ in range(n + 1)]
    demands = [0] + [rng.randint(1, capacity) for _ in range(n)]
    return make_instance("random", demands, capacity, n, euclidean_matrix(coords))


def test_random_against_brute_force():
    rng = random.Random(42)
    checked = 0
    for _ in range(300):
        n = rng.randint(1, 9)
        inst = random_instance(rng, n, capacity=rng.randint(5, 30))
        tour = list(range(1, n + 1))
        rng.shuffle(tour)

        # Unlimited fleet
        cost, routes = split(inst, tour)
        bf_cost, _ = brute_force_split(inst, tour)
        assert cost == bf_cost, (cost, bf_cost)
        check_routes(inst, tour, cost, routes)

        # Fleet limit K = 1..n
        for K in range(1, n + 1):
            cost, routes = split_with_fleet(inst, tour, K)
            bf_cost, _ = brute_force_split(inst, tour, K)
            assert cost == bf_cost, (K, cost, bf_cost)
            if cost != math.inf:
                check_routes(inst, tour, cost, routes, K)
            else:
                assert routes == []
        checked += 1
    print("random tests vs brute force:", checked, "instances OK")


if __name__ == "__main__":
    test_worked_example()
    test_worked_example_fleet()
    test_fleet_limit_changes_answer()
    test_random_against_brute_force()
    print("ALL TESTS PASSED")
