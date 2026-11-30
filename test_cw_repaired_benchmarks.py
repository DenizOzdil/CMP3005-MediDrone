
from time import perf_counter
from math import isclose

from src.parser import parse_instance
from src.clarke_wright import (
    clarke_wright,
    clarke_wright_repaired
)
from src.validator import evaluate_solution


# Required public benchmark instances.
benchmark_files = [
    "A-n32-k5.vrp",
    "A-n45-k6.vrp",
    "A-n60-k9.vrp",
    "A-n80-k10.vrp"
]


for filename in benchmark_files:

    # Load the benchmark instance.
    instance = parse_instance(
        "data/benchmarks/" + filename
    )

    # Measure classical Clarke-Wright runtime.
    start_time = perf_counter()

    classical_solution = clarke_wright(instance)

    classical_runtime = (
        perf_counter() - start_time
    ) * 1000

    # Measure complete CW with fleet repair runtime.
    start_time = perf_counter()

    repaired_solution = clarke_wright_repaired(
        instance
    )

    repaired_runtime = (
        perf_counter() - start_time
    ) * 1000

    # Independently validate the repaired solution.
    checked_solution = evaluate_solution(
        instance,
        repaired_solution.routes
    )

    # Verify the returned transportation cost.
    assert isclose(
        repaired_solution.cost,
        checked_solution.cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    # Verify consistency of feasibility and loads.
    assert (
        repaired_solution.feasible
        == checked_solution.feasible
    )

    assert (
        repaired_solution.route_loads
        == checked_solution.route_loads
    )

    # Verify that all customer demand is preserved.
    assert sum(
        repaired_solution.route_loads
    ) == sum(instance.demands)

    # All four known benchmarks should now be feasible.
    assert repaired_solution.feasible is True

    # Verify the fleet constraint.
    assert (
        len(repaired_solution.routes)
        <= instance.vehicle_limit
    )

    # Already feasible classical solutions
    # should remain unchanged.
    if classical_solution.feasible:

        assert (
            repaired_solution.routes
            == classical_solution.routes
        )

        assert (
            repaired_solution.cost
            == classical_solution.cost
        )

    # Display benchmark results.
    print("=" * 60)
    print("Instance:", instance.name)
    print("Customers:", instance.n)
    print("Vehicle limit:", instance.vehicle_limit)

    print("-" * 60)
    print("CLASSICAL CLARKE-WRIGHT")

    print("Cost:", classical_solution.cost)
    print("Vehicles:", len(classical_solution.routes))
    print("Feasible:", classical_solution.feasible)
    print("Runtime (ms):", round(classical_runtime, 3))

    print("-" * 60)
    print("CLARKE-WRIGHT WITH FLEET REPAIR")

    print("Cost:", repaired_solution.cost)
    print("Vehicles:", len(repaired_solution.routes))
    print("Feasible:", repaired_solution.feasible)
    print("Runtime (ms):", round(repaired_runtime, 3))

    # Calculate the BKS gap.
    if instance.bks is not None:

        gap = (
            (repaired_solution.cost - instance.bks)
            / instance.bks
        ) * 100

        print("BKS:", instance.bks)
        print("BKS gap (%):", round(gap, 2))

    # Report whether repair was required.
    print(
        "Repair required:",
        not classical_solution.feasible
    )

    print("All validation tests passed.")


print("=" * 60)
print("All repaired benchmark tests passed.")
