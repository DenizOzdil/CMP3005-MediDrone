
from time import perf_counter

from src.parser import parse_instance
from src.clarke_wright import clarke_wright
from src.validator import evaluate_solution


# List of benchmark files to be tested.
benchmark_files = [
    "A-n32-k5.vrp",
    "A-n45-k6.vrp",
    "A-n60-k9.vrp",
    "A-n80-k10.vrp"
]


# Execute Clarke-Wright for every benchmark.
for filename in benchmark_files:

    # Construct the benchmark file path.
    filepath = "data/benchmarks/" + filename

    # Load the benchmark instance.
    instance = parse_instance(filepath)

    # Record the algorithm starting time.
    start_time = perf_counter()

    # Execute the Clarke-Wright algorithm.
    solution = clarke_wright(instance)

    # Record the algorithm finishing time.
    end_time = perf_counter()

    # Calculate execution time in milliseconds.
    runtime_ms = (end_time - start_time) * 1000

    # Independently evaluate the returned solution.
    checked_solution = evaluate_solution(
        instance,
        solution.routes
    )

    # Verify consistency of the returned solution.
    assert solution.cost == checked_solution.cost
    assert solution.feasible == checked_solution.feasible
    assert solution.route_loads == checked_solution.route_loads

    # Collect all customers from the generated routes.
    all_customers = [
        customer
        for route in solution.routes
        for customer in route
    ]

    # Verify that every customer is served exactly once.
    assert len(all_customers) == instance.n

    assert set(all_customers) == set(
        range(1, instance.n + 1)
    )

    # Verify that every vehicle respects capacity.
    assert all(
        load <= instance.capacity
        for load in solution.route_loads
    )

    # Verify that all demand is preserved.
    assert (
        sum(solution.route_loads)
        == sum(instance.demands)
    )

    # Display benchmark results.
    print("=" * 50)
    print("Instance:", instance.name)
    print("Customers:", instance.n)
    print("Vehicle capacity:", instance.capacity)
    print("Vehicle limit:", instance.vehicle_limit)
    print("Vehicles used:", len(solution.routes))
    print("Total demand:", sum(instance.demands))
    print("Total cost:", solution.cost)
    print("Feasible:", solution.feasible)
    print("Runtime (ms):", round(runtime_ms, 3))

    # Calculate the gap only for feasible solutions.
    if instance.bks is not None and solution.feasible:

        gap = (
            (solution.cost - instance.bks)
            / instance.bks
        ) * 100

        print("Best-known cost:", instance.bks)
        print("BKS gap (%):", round(gap, 2))

    else:

        print("BKS gap: N/A")

    # Display the generated routes.
    for index, route in enumerate(solution.routes):

        print(
            "Route", index + 1,
            ":", route,
            "| Load:", solution.route_loads[index]
        )

    # Report any fleet-limit violation.
    if len(solution.routes) > instance.vehicle_limit:

        print("WARNING: Vehicle limit exceeded.")

    print("Structural and consistency tests passed.")


print("=" * 50)
print("All benchmark evaluations completed.")
