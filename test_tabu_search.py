
"""
Tests for relocate_delta in src/tabu_search.py.

For every possible relocate move, the delta predicted by relocate_delta
is compared with the actual change in total cost, which is computed
independently by the validator.

Verification script written with AI assistance (Claude), see Appendix B.
"""

from math import isclose

from src.parser import parse_instance
from src.clarke_wright import clarke_wright_repaired
from src.validator import calculate_total_cost
from src.tabu_search import relocate_delta


# Required public benchmark instances.
benchmark_files = [
    "A-n32-k5.vrp",
    "A-n45-k6.vrp",
    "A-n60-k9.vrp",
    "A-n80-k10.vrp"
]


# ==========================================
# RELOCATE DELTA TESTS
# ==========================================

for filename in benchmark_files:

    # Load the benchmark instance.
    instance = parse_instance("data/benchmarks/" + filename)

    # Use the fleet-feasible Clarke-Wright solution as the starting point.
    routes = clarke_wright_repaired(instance).routes

    # Keep an untouched copy to verify that relocate_delta
    # does not modify the routes it receives.
    original_routes = [route.copy() for route in routes]

    # Independently calculate the starting cost.
    old_cost = calculate_total_cost(instance, routes)

    tested_moves = 0
    same_route_moves = 0

    for from_route in range(len(routes)):

        for from_pos in range(len(routes[from_route])):

            for to_route in range(len(routes)):

                # Allowed insertion positions
                # (see the relocate_delta docstring).
                if from_route == to_route:
                    last_pos = len(routes[to_route]) - 1
                else:
                    last_pos = len(routes[to_route])

                for to_pos in range(last_pos + 1):

                    # Predicted change in total cost.
                    predicted = relocate_delta(
                        instance,
                        routes,
                        from_route,
                        from_pos,
                        to_route,
                        to_pos
                    )

                    # Apply the same move on a copy of the routes.
                    new_routes = [route.copy() for route in routes]

                    customer = new_routes[from_route].pop(from_pos)

                    new_routes[to_route].insert(to_pos, customer)

                    # Actual change in total cost.
                    actual = (
                        calculate_total_cost(instance, new_routes)
                        - old_cost
                    )

                    # Both calculations must agree.
                    assert isclose(
                        predicted,
                        actual,
                        rel_tol=1e-9,
                        abs_tol=1e-9
                    ), (
                        "Wrong delta: customer " + str(customer)
                        + " from route " + str(from_route)
                        + " position " + str(from_pos)
                        + " to route " + str(to_route)
                        + " position " + str(to_pos)
                        + " | predicted " + str(predicted)
                        + " | actual " + str(actual)
                    )

                    tested_moves += 1

                    if from_route == to_route:
                        same_route_moves += 1

    # Verify that relocate_delta did not modify the routes.
    assert routes == original_routes

    # Display the results for this benchmark.
    print("=" * 50)
    print("Instance:", instance.name)
    print("Starting cost:", old_cost)
    print("Relocate moves tested:", tested_moves)
    print("  between different routes:", tested_moves - same_route_moves)
    print("  within the same route:", same_route_moves)
    print("Route protection test passed.")


print("=" * 50)
print("All relocate delta tests passed.")
