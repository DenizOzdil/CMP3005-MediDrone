
import math
import time

from pathlib import Path

from src.instance import Instance
from src.solution import Solution

from src.validator import evaluate_solution

from src.tiny_generator import (
    TEAM_SEED,
    TINY_INSTANCE_SIZES,
    load_tiny_instance
)

from src.exact_solver import solve_exact_cvrp

from src.clarke_wright import (
    clarke_wright,
    clarke_wright_repaired
)


# Independently verified optimal costs
# from our previous exhaustive tests.
EXPECTED_OPTIMAL_COSTS = {
    7: 370.77671341,
    8: 322.07933769,
    9: 295.88748915
}

def calculate_optimality_gap(
    solution: Solution,
    optimal_cost: float
) -> float | None:

    # Infeasible solutions cannot be
    # meaningfully compared with the optimum.
    if not solution.feasible:
        return None

    # Protect against invalid reference costs.
    if not math.isfinite(optimal_cost):
        raise ValueError(
            "Optimal cost must be finite."
        )

    if optimal_cost <= 0:
        raise ValueError(
            "Optimal cost must be positive."
        )

    # Handle negligible floating-point differences.
    if math.isclose(
        solution.cost,
        optimal_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        return 0.0

    gap = (
        (solution.cost - optimal_cost)
        / optimal_cost
        * 100
    )

    # A feasible heuristic solution cannot
    # improve upon a verified global optimum.
    if gap < 0:
        raise AssertionError(
            "Heuristic cost is below the exact optimum."
        )

    return gap

def verify_solution(
    instance: Instance,
    solution: Solution
) -> None:

    # Independently evaluate the returned routes
    # using our shared solution validator.
    evaluated = evaluate_solution(
        instance,
        solution.routes
    )

    # Verify the reported feasibility.
    assert (
        evaluated.feasible
        == solution.feasible
    )

    # Verify the reported route loads.
    assert (
        evaluated.route_loads
        == solution.route_loads
    )

    # Verify the reported transportation cost.
    assert math.isclose(
        evaluated.cost,
        solution.cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    # Additional checks for feasible solutions.
    if solution.feasible:

        # Every customer must be visited once.
        visited = [
            customer
            for route in solution.routes
            for customer in route
        ]

        assert sorted(visited) == list(
            range(1, instance.n + 1)
        )

        # Every route must be non-empty.
        assert all(
            len(route) > 0
            for route in solution.routes
        )

        # Respect the vehicle limit.
        assert (
            len(solution.routes)
            <= instance.vehicle_limit
        )

        # Respect individual vehicle capacities.
        assert all(
            load <= instance.capacity
            for load in solution.route_loads
        )

        # Serve the complete customer demand.
        assert sum(solution.route_loads) == sum(
            instance.demands
        )

def display_solution(
    algorithm_name: str,
    solution: Solution,
    runtime: float,
    optimal_cost: float
) -> None:

    print("-" * 60)
    print("Algorithm:", algorithm_name)

    print("Feasible:", solution.feasible)
    print("Vehicles used:", len(solution.routes))

    print(
        "Transportation cost:",
        f"{solution.cost:.8f}"
    )

    print(
        "Runtime:",
        f"{runtime * 1000:.3f} ms"
    )

    gap = calculate_optimality_gap(
        solution,
        optimal_cost
    )

    if gap is None:

        print("Optimality gap: N/A")

    else:

        print(
            "Optimality gap:",
            f"{gap:.6f}%"
        )

    for index, route in enumerate(
        solution.routes
    ):

        print(
            f"Vehicle {index + 1}:",
            [0] + route + [0]
        )

        print(
            "  Load:",
            solution.route_loads[index]
        )

def main() -> None:

    print("=" * 60)
    print("CLARKE-WRIGHT TINY INSTANCE COMPARISON")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent

    cw_feasible_count = 0
    repaired_feasible_count = 0

    cw_optimal_count = 0
    repaired_optimal_count = 0

    cw_gaps: list[float] = []
    repaired_gaps: list[float] = []

    for n in TINY_INSTANCE_SIZES:

        filepath = (
            project_root
            / "data"
            / "tiny"
            / f"Tiny-{n}-{TEAM_SEED + n}.json"
        )

        instance = load_tiny_instance(
            str(filepath)
        )

        print("=" * 60)
        print("Instance:", instance.name)
        print("=" * 60)

        print("Customers:", instance.n)
        print("Total demand:", sum(instance.demands))
        print("Vehicle capacity:", instance.capacity)
        print("Vehicle limit:", instance.vehicle_limit)

        # ======================================
        # EXACT DYNAMIC PROGRAMMING
        # ======================================

        start_time = time.perf_counter()

        exact_solution = solve_exact_cvrp(
            instance
        )

        exact_runtime = (
            time.perf_counter() - start_time
        )

        verify_solution(
            instance,
            exact_solution
        )

        assert exact_solution.feasible

        # Verify the previously established optimum.
        assert math.isclose(
            exact_solution.cost,
            EXPECTED_OPTIMAL_COSTS[n],
            rel_tol=1e-9,
            abs_tol=1e-8
        )

        optimal_cost = exact_solution.cost

        display_solution(
            "Exact Dynamic Programming",
            exact_solution,
            exact_runtime,
            optimal_cost
        )

        # ======================================
        # CLASSICAL CLARKE-WRIGHT
        # ======================================

        start_time = time.perf_counter()

        cw_solution = clarke_wright(
            instance
        )

        cw_runtime = (
            time.perf_counter() - start_time
        )

        verify_solution(
            instance,
            cw_solution
        )

        display_solution(
            "Classical Clarke-Wright",
            cw_solution,
            cw_runtime,
            optimal_cost
        )

        cw_gap = calculate_optimality_gap(
            cw_solution,
            optimal_cost
        )

        if cw_gap is not None:

            cw_feasible_count += 1
            cw_gaps.append(cw_gap)

            if cw_gap == 0.0:
                cw_optimal_count += 1

        # ======================================
        # REPAIRED CLARKE-WRIGHT
        # ======================================

        start_time = time.perf_counter()

        repaired_solution = (
            clarke_wright_repaired(instance)
        )

        repaired_runtime = (
            time.perf_counter() - start_time
        )

        verify_solution(
            instance,
            repaired_solution
        )

        display_solution(
            "Repaired Clarke-Wright",
            repaired_solution,
            repaired_runtime,
            optimal_cost
        )

        repaired_gap = calculate_optimality_gap(
            repaired_solution,
            optimal_cost
        )

        if repaired_gap is not None:

            repaired_feasible_count += 1
            repaired_gaps.append(repaired_gap)

            if repaired_gap == 0.0:
                repaired_optimal_count += 1

        # ======================================
        # REPAIR BEHAVIOR VERIFICATION
        # ======================================

        if cw_solution.feasible:

            # Repair must not modify a solution
            # that is already feasible.
            assert repaired_solution.routes == (
                cw_solution.routes
            )

            assert repaired_solution.route_loads == (
                cw_solution.route_loads
            )

            assert math.isclose(
                repaired_solution.cost,
                cw_solution.cost,
                rel_tol=1e-9,
                abs_tol=1e-9
            )

            assert repaired_solution.feasible

            print(
                "Already-feasible solution "
                "preservation passed."
            )

        print(
            "All solution consistency checks passed."
        )

    # ==========================================
    # FINAL EXPERIMENT SUMMARY
    # ==========================================

    total_instances = len(TINY_INSTANCE_SIZES)

    print("=" * 60)
    print("FINAL COMPARISON SUMMARY")
    print("=" * 60)

    print("Total instances:", total_instances)

    print(
        "Classical CW feasible:",
        f"{cw_feasible_count}/{total_instances}"
    )

    print(
        "Repaired CW feasible:",
        f"{repaired_feasible_count}/{total_instances}"
    )

    print(
        "Classical CW optimal:",
        f"{cw_optimal_count}/{total_instances}"
    )

    print(
        "Repaired CW optimal:",
        f"{repaired_optimal_count}/{total_instances}"
    )

    if cw_gaps:

        print(
            "Classical CW mean feasible gap:",
            f"{sum(cw_gaps) / len(cw_gaps):.6f}%"
        )

    else:

        print(
            "Classical CW mean feasible gap: N/A"
        )

    if repaired_gaps:

        print(
            "Repaired CW mean feasible gap:",
            f"{sum(repaired_gaps) / len(repaired_gaps):.6f}%"
        )

    else:

        print(
            "Repaired CW mean feasible gap: N/A"
        )

    print("=" * 60)
    print("All tiny instance comparison tests passed.")


if __name__ == "__main__":
    main()
