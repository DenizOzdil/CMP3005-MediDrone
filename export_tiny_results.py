
import csv
import json
import math
import time

from pathlib import Path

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

from src.validator import evaluate_solution


# Previously verified using exhaustive brute force.
VERIFIED_OPTIMA = {
    7: 370.77671341,
    8: 322.07933769,
    9: 295.88748915
}


def main() -> None:

    project_root = Path(__file__).resolve().parent

    output_directory = project_root / "results"

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    optimal_solutions = {}
    comparison_rows = []

    print("=" * 60)
    print("TINY INSTANCE RESULTS EXPORT")
    print("=" * 60)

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

        print("-" * 60)
        print("Instance:", instance.name)

        # Calculate the full-precision exact optimum.
        start_time = time.perf_counter()

        exact_solution = solve_exact_cvrp(instance)

        exact_runtime = (
            time.perf_counter() - start_time
        )

        assert exact_solution.feasible

        # Confirm agreement with the previously
        # established brute-force reference.
        assert math.isclose(
            exact_solution.cost,
            VERIFIED_OPTIMA[n],
            rel_tol=1e-9,
            abs_tol=1e-8
        )

        optimal_cost = exact_solution.cost

        # Store the verified ground-truth solution.
        optimal_solutions[instance.name] = {
            "customers": instance.n,
            "seed": TEAM_SEED + n,
            "capacity": instance.capacity,
            "vehicle_limit": instance.vehicle_limit,
            "vehicles_used": len(exact_solution.routes),
            "total_demand": sum(instance.demands),
            "optimal_cost": optimal_cost,
            "routes": exact_solution.routes,
            "route_loads": exact_solution.route_loads,
            "feasible": exact_solution.feasible,
            "verification_method": (
                "Exhaustive permutation and split enumeration"
            )
        }

        # Run both Clarke-Wright implementations.
        start_time = time.perf_counter()

        cw_solution = clarke_wright(instance)

        cw_runtime = (
            time.perf_counter() - start_time
        )

        start_time = time.perf_counter()

        repaired_solution = (
            clarke_wright_repaired(instance)
        )

        repaired_runtime = (
            time.perf_counter() - start_time
        )

        algorithms = [
            ("Exact DP", exact_solution, exact_runtime),
            ("CW", cw_solution, cw_runtime),
            ("CW-R", repaired_solution, repaired_runtime)
        ]

        for name, solution, runtime in algorithms:

            # Verify the returned solution.
            evaluated = evaluate_solution(
                instance,
                solution.routes
            )

            assert evaluated.feasible == solution.feasible

            assert evaluated.route_loads == solution.route_loads

            assert math.isclose(
                evaluated.cost,
                solution.cost,
                rel_tol=1e-9,
                abs_tol=1e-9
            )

            # Calculate gaps only for feasible solutions.
            if solution.feasible:

                if math.isclose(
                    solution.cost,
                    optimal_cost,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                ):

                    gap = 0.0

                else:

                    gap = (
                        (solution.cost - optimal_cost)
                        / optimal_cost
                        * 100
                    )

                assert gap >= 0.0

            else:

                gap = None

            # Store one experimental result per algorithm.
            comparison_rows.append({
                "instance": instance.name,
                "customers": instance.n,
                "seed": TEAM_SEED + n,
                "algorithm": name,
                "capacity": instance.capacity,
                "vehicle_limit": instance.vehicle_limit,
                "vehicles_used": len(solution.routes),
                "feasible": solution.feasible,
                "cost": solution.cost,
                "optimal_cost": optimal_cost,
                "gap_percent": gap,
                "runtime_ms": runtime * 1000
            })

            print(
                f"{name}: "
                f"cost={solution.cost:.8f}, "
                f"feasible={solution.feasible}"
            )

    # ==========================================
    # EXPORT EXACT OPTIMAL SOLUTIONS AS JSON
    # ==========================================

    json_path = (
        output_directory
        / "tiny_optimal_solutions.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            optimal_solutions,
            file,
            indent=4,
            allow_nan=False
        )

    # ==========================================
    # EXPORT COMPARISON RESULTS AS CSV
    # ==========================================

    csv_path = (
        output_directory
        / "tiny_algorithm_comparison.csv"
    )

    fieldnames = [
        "instance",
        "customers",
        "seed",
        "algorithm",
        "capacity",
        "vehicle_limit",
        "vehicles_used",
        "feasible",
        "cost",
        "optimal_cost",
        "gap_percent",
        "runtime_ms"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(comparison_rows)

    # ==========================================
    # VERIFY EXPORTED FILES
    # ==========================================

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as file:

        loaded_optima = json.load(file)

    assert loaded_optima == optimal_solutions

    assert len(loaded_optima) == 3

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as file:

        loaded_rows = list(csv.DictReader(file))

    assert len(loaded_rows) == 9

    assert sum(
        row["feasible"] == "True"
        for row in loaded_rows
    ) == 8

    assert sum(
        row["gap_percent"] == ""
        for row in loaded_rows
    ) == 1

    print("=" * 60)
    print("EXPORT SUMMARY")
    print("=" * 60)

    print("Optimal solutions exported:", len(loaded_optima))
    print("Comparison rows exported:", len(loaded_rows))

    print("JSON verification passed.")
    print("CSV verification passed.")

    print("JSON file:", json_path)
    print("CSV file:", csv_path)

    print("=" * 60)
    print("All tiny instance results successfully exported.")


if __name__ == "__main__":
    main()
