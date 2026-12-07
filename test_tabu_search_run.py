
"""
Runs Tabu Search on the benchmark instances and checks the results.

For every instance, Tabu Search starts from the fleet-feasible
Clarke-Wright solution. The returned solution is checked with the
shared validator: it must be feasible, use at most K vehicles and be
at least as good as the starting solution.

Verification script written with AI assistance (Claude), see Appendix B.
"""

from math import isclose

from src.parser import parse_instance
from src.clarke_wright import clarke_wright_repaired
from src.validator import evaluate_solution
from src.tabu_search import tabu_search


# Short time limit so that the test finishes quickly.
# The real experiments use 30 s (n <= 50) and 60 s (larger n).
TIME_LIMIT = 10.0
SEED = 1

benchmark_files = [
    "A-n32-k5.vrp",
    "A-n45-k6.vrp",
    "A-n60-k9.vrp",
    "A-n80-k10.vrp"
]


for filename in benchmark_files:

    # Load the benchmark instance.
    instance = parse_instance("data/benchmarks/" + filename)

    # Starting solution.
    start_solution = clarke_wright_repaired(instance)

    # Keep copies to verify that Tabu Search does not modify its input.
    original_routes = [route.copy() for route in start_solution.routes]
    original_cost = start_solution.cost

    # Run Tabu Search.
    best_solution, stats = tabu_search(
        instance,
        start_solution,
        time_limit=TIME_LIMIT,
        seed=SEED
    )

    # Independently evaluate the returned routes.
    checked = evaluate_solution(instance, best_solution.routes)

    # The result must be feasible.
    assert checked.feasible is True

    # At most K vehicles.
    assert len(best_solution.routes) <= instance.vehicle_limit

    # Every customer exactly once.
    all_customers = sorted(
        customer
        for route in best_solution.routes
        for customer in route
    )
    assert all_customers == list(range(1, instance.n + 1))

    # Never worse than the starting solution.
    assert best_solution.cost <= start_solution.cost + 1e-9

    # The reported cost matches the validator.
    assert isclose(best_solution.cost, checked.cost, abs_tol=1e-9)

    # The best cost in the history never increases.
    costs = [cost for seconds, cost in stats["history"]]
    assert all(a >= b for a, b in zip(costs, costs[1:]))

    # The last history entry is the returned cost.
    assert isclose(costs[-1], best_solution.cost, abs_tol=1e-9)

    # The starting solution was not modified.
    assert start_solution.routes == original_routes
    assert start_solution.cost == original_cost

    # Display the results.
    print("=" * 50)
    print("Instance:", instance.name)
    print("Clarke-Wright cost:", start_solution.cost)
    print("Tabu Search cost:", best_solution.cost)

    improvement = (
        (start_solution.cost - best_solution.cost)
        / start_solution.cost
    ) * 100
    print("Improvement over CW (%):", round(improvement, 2))

    if instance.bks is not None:
        gap = (
            (best_solution.cost - instance.bks)
            / instance.bks
        ) * 100
        print("BKS:", instance.bks)
        print("BKS gap (%):", round(gap, 2))

    print("Vehicles used:", len(best_solution.routes),
          "/", instance.vehicle_limit)
    print("Iterations:", stats["iterations"])
    print("Moves applied:", stats["move_counts"])
    print("Improvements found:", len(stats["history"]) - 1)

    for index, route in enumerate(best_solution.routes):
        print(
            "Route", index + 1,
            ":", route,
            "| Load:", best_solution.route_loads[index]
        )

    print("All checks passed.")


print("=" * 50)
print("All Tabu Search run tests passed.")
