
import math
import time

from pathlib import Path

from src.instance import Instance
from src.solution import Solution

from src.medidrone_generator import (
    TEAM_SEED,
    load_medidrone_instance
)

from src.clarke_wright import (
    clarke_wright,
    clarke_wright_repaired
)

from src.validator import (
    evaluate_solution,
    is_feasible
)

def validate_solution(
    instance: Instance,
    solution: Solution
) -> None:

    # Test 1: Collect all visited customers.
    visited_customers = [
        customer
        for route in solution.routes
        for customer in route
    ]

    # Verify that every customer is visited exactly once.
    assert len(visited_customers) == instance.n

    assert set(visited_customers) == set(
        range(1, instance.n + 1)
    )

    print("Customer coverage test passed.")


    # Test 2: Verify that no route is empty.
    assert all(
        len(route) > 0
        for route in solution.routes
    )

    print("Non-empty route test passed.")


    # Test 3: Independently calculate route loads.
    calculated_loads = [
        sum(
            instance.demands[customer]
            for customer in route
        )
        for route in solution.routes
    ]

    assert calculated_loads == solution.route_loads

    print("Route load verification passed.")


    # Test 4: Verify vehicle capacity constraints.
    assert all(
        load <= instance.capacity
        for load in calculated_loads
    )

    print("Capacity constraint test passed.")


    # Test 5: Verify total demand preservation.
    assert sum(calculated_loads) == sum(
        instance.demands
    )

    print("Demand preservation test passed.")


    # Test 6: Verify the vehicle limit.
    assert len(solution.routes) <= instance.vehicle_limit

    print("Vehicle limit test passed.")


    # Test 7: Independently calculate transportation cost.
    calculated_cost = 0.0

    for route in solution.routes:

        # Include the depot at both ends of the route.
        complete_route = [0] + route + [0]

        # Sum all consecutive transportation costs.
        for i in range(len(complete_route) - 1):

            customer_a = complete_route[i]
            customer_b = complete_route[i + 1]

            calculated_cost += instance.distances[
                customer_a
            ][customer_b]

    assert math.isclose(
        calculated_cost,
        solution.cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    print("Independent cost verification passed.")


    # Test 8: Verify using the shared project validator.
    verified_solution = evaluate_solution(
        instance,
        solution.routes
    )

    assert math.isclose(
        verified_solution.cost,
        solution.cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert (
        verified_solution.route_loads
        == solution.route_loads
    )

    assert verified_solution.feasible is True

    print("Shared validator verification passed.")


    # Test 9: Verify the reported feasibility.
    assert is_feasible(
        instance,
        solution.routes
    ) is True

    assert solution.feasible is True

    print("Final feasibility verification passed.")

    print(
        "Independently calculated cost:",
        round(calculated_cost, 2)
    )

    print(
        "Total customers served:",
        len(visited_customers)
    )

    print(
        "Total demand served:",
        sum(calculated_loads)
    )

    print("All solution validation tests passed.")

def main() -> None:

    # Determine the project root directory.
    project_root = Path(__file__).resolve().parent

    # Locate the official MediDrone dataset.
    dataset_path = (
        project_root
        / "data"
        / "medidrone"
        / f"MediDrone-{TEAM_SEED}.json"
    )

    # Load the official saved instance.
    instance = load_medidrone_instance(
        str(dataset_path)
    )

    # Display the instance information.
    print("=" * 60)
    print("MEDIDRONE CLARKE-WRIGHT INTEGRATION TEST")
    print("=" * 60)

    print("Instance:", instance.name)
    print("Customers:", instance.n)
    print("Total demand:", sum(instance.demands))
    print("Vehicle capacity:", instance.capacity)
    print("Vehicle limit:", instance.vehicle_limit)

    # Verify that the correct dataset is loaded.
    assert instance.n == 100
    assert sum(instance.demands) == 1705
    assert instance.capacity == 100
    assert instance.vehicle_limit == 19

    print("Dataset loading test passed.")

    # ==========================================
    # CLASSICAL CLARKE-WRIGHT
    # ==========================================

    # Record the algorithm starting time.
    start_time = time.perf_counter()

    # Execute classical Clarke-Wright.
    classical_solution = clarke_wright(instance)

    # Calculate the algorithm execution time.
    classical_runtime = (
        time.perf_counter() - start_time
    )

    # Display the algorithm results.
    print("=" * 60)
    print("CLASSICAL CLARKE-WRIGHT RESULTS")
    print("=" * 60)

    print("Instance:", instance.name)

    print(
        "Transportation cost:",
        round(classical_solution.cost, 2)
    )

    print(
        "Vehicles used:",
        len(classical_solution.routes)
    )

    print("Vehicle limit:", instance.vehicle_limit)

    print(
        "Feasible:",
        classical_solution.feasible
    )

    print(
        "Runtime (ms):",
        round(classical_runtime * 1000, 3)
    )

    # Display every route and its corresponding load.
    print("-" * 60)

    for index, route in enumerate(
        classical_solution.routes
    ):

        print(
            "Route", index + 1,
            "| Load:", classical_solution.route_loads[index],
            "| Customers:", len(route),
            "| Sequence:", [0] + route + [0]
        )

    print("=" * 60)


    # ==========================================
    # CLARKE-WRIGHT WITH FLEET REPAIR
    # ==========================================

    # Record the algorithm starting time.
    start_time = time.perf_counter()

    # Execute Clarke-Wright with fleet repair.
    repaired_solution = clarke_wright_repaired(
        instance
    )

    # Calculate algorithm execution time.
    repaired_runtime = (
        time.perf_counter() - start_time
    )

    # Display the repaired algorithm results.
    print("=" * 60)
    print("CLARKE-WRIGHT WITH FLEET REPAIR")
    print("=" * 60)

    print("Instance:", instance.name)

    print(
        "Transportation cost:",
        round(repaired_solution.cost, 2)
    )

    print(
        "Vehicles used:",
        len(repaired_solution.routes)
    )

    print("Vehicle limit:", instance.vehicle_limit)

    print("Feasible:", repaired_solution.feasible)

    print(
        "Runtime (ms):",
        round(repaired_runtime * 1000, 3)
    )

    # Display every route and its corresponding load.
    print("-" * 60)

    for index, route in enumerate(
        repaired_solution.routes
    ):

        print(
            "Route", index + 1,
            "| Load:", repaired_solution.route_loads[index],
            "| Customers:", len(route),
            "| Sequence:", [0] + route + [0]
        )

    # Determine whether fleet repair was required.
    repair_required = not classical_solution.feasible

    print("-" * 60)
    print("Fleet repair required:", repair_required)

    # Verify that an already feasible solution
    # is preserved by the fleet repair wrapper.
    if classical_solution.feasible:

        assert (
            repaired_solution.routes
            == classical_solution.routes
        )

        assert (
            repaired_solution.route_loads
            == classical_solution.route_loads
        )

        assert math.isclose(
            repaired_solution.cost,
            classical_solution.cost,
            rel_tol=1e-9,
            abs_tol=1e-9
        )

        assert repaired_solution.feasible is True

        print("Already feasible solution preserved.")

    print("=" * 60)
    print("Fleet repair integration test passed.")

    # ==========================================
    # INDEPENDENT SOLUTION VALIDATION
    # ==========================================

    print("=" * 60)
    print("CLASSICAL CLARKE-WRIGHT VALIDATION")
    print("=" * 60)

    validate_solution(
        instance,
        classical_solution
    )

    print("=" * 60)
    print("REPAIRED CLARKE-WRIGHT VALIDATION")
    print("=" * 60)

    validate_solution(
        instance,
        repaired_solution
    )

    print("=" * 60)
    print("Both solutions independently verified.")

    # ==========================================
    # FINAL ALGORITHM COMPARISON
    # ==========================================

    # Calculate the transportation cost difference.
    cost_difference = (
        repaired_solution.cost
        - classical_solution.cost
    )

    # Calculate the percentage cost change.
    cost_change_percentage = (
        cost_difference / classical_solution.cost
    ) * 100

    # Calculate the number of eliminated vehicles.
    vehicles_eliminated = (
        len(classical_solution.routes)
        - len(repaired_solution.routes)
    )

    # Calculate fleet utilization percentages.
    classical_utilization = (
        sum(classical_solution.route_loads)
        / (
            len(classical_solution.routes)
            * instance.capacity
        )
    ) * 100

    repaired_utilization = (
        sum(repaired_solution.route_loads)
        / (
            len(repaired_solution.routes)
            * instance.capacity
        )
    ) * 100

    # Display the final comparison.
    print("=" * 60)
    print("FINAL ALGORITHM COMPARISON")
    print("=" * 60)

    print("Instance:", instance.name)

    print(
        "Classical cost:",
        round(classical_solution.cost, 2)
    )

    print(
        "Repaired cost:",
        round(repaired_solution.cost, 2)
    )

    print(
        "Cost difference:",
        round(cost_difference, 2)
    )

    print(
        "Cost change (%):",
        round(cost_change_percentage, 2)
    )

    print(
        "Classical vehicles:",
        len(classical_solution.routes)
    )

    print(
        "Repaired vehicles:",
        len(repaired_solution.routes)
    )

    print(
        "Vehicles eliminated:",
        vehicles_eliminated
    )

    print(
        "Classical utilization (%):",
        round(classical_utilization, 2)
    )

    print(
        "Repaired utilization (%):",
        round(repaired_utilization, 2)
    )

    print(
        "Classical runtime (ms):",
        round(classical_runtime * 1000, 3)
    )

    print(
        "Repaired runtime (ms):",
        round(repaired_runtime * 1000, 3)
    )

    print(
        "Classical feasible:",
        classical_solution.feasible
    )

    print(
        "Repaired feasible:",
        repaired_solution.feasible
    )

    print(
        "Fleet repair required:",
        not classical_solution.feasible
    )

    print("=" * 60)
    print("All MediDrone integration checks passed.")

if __name__ == "__main__":
    main()
