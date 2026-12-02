
import random
import math
import json
import tempfile

from pathlib import Path

from src.instance import Instance

from src.tiny_generator import (
    TEAM_SEED,
    TINY_INSTANCE_SIZES,
    AREA_SIZE,
    DEPOT,
    MIN_DEMAND,
    MAX_DEMAND,
    VEHICLE_CAPACITY,
    generate_tiny_coordinates,
    generate_tiny_demands,
    calculate_tiny_vehicle_limit,
    build_tiny_distance_matrix,
    generate_tiny_instance,
    save_tiny_instance,
    load_tiny_instance
)


def test_generate_tiny_coordinates() -> None:

    print("=" * 60)
    print("TINY INSTANCE COORDINATE TESTS")
    print("=" * 60)

    # Test all three required instance sizes.
    for n in TINY_INSTANCE_SIZES:

        # Use a different reproducible seed for each size.
        seed = TEAM_SEED + n

        rng = random.Random(seed)

        coordinates = generate_tiny_coordinates(
            rng, n
        )

        print("-" * 60)
        print("Customers:", n)
        print("Random seed:", seed)

        # Test 1: Correct number of coordinates.
        assert len(coordinates) == n + 1

        print("Coordinate count test passed.")

        # Test 2: Correct depot location.
        assert coordinates[0] == DEPOT

        print("Depot location test passed.")

        # Test 3: Coordinates remain inside the area.
        assert all(
            0 <= x <= AREA_SIZE
            and 0 <= y <= AREA_SIZE
            for x, y in coordinates
        )

        print("Coordinate boundary test passed.")

        # Test 4: Every location is unique.
        assert len(set(coordinates)) == n + 1

        print("Coordinate uniqueness test passed.")

        # Test 5: Reproducibility.
        second_rng = random.Random(seed)

        second_coordinates = (
            generate_tiny_coordinates(second_rng, n)
        )

        assert coordinates == second_coordinates

        print("Reproducibility test passed.")

        # Display all generated coordinates.
        print("Generated coordinates:")

        for index, point in enumerate(coordinates):
            print(f"Node {index}: {point}")

    print("=" * 60)
    print("All tiny coordinate tests passed.")


def test_generate_tiny_demands() -> None:

    print("=" * 60)
    print("TINY INSTANCE DEMAND TESTS")
    print("=" * 60)

    for n in TINY_INSTANCE_SIZES:

        seed = TEAM_SEED + n

        rng = random.Random(seed)

        # Generate coordinates first to preserve
        # the intended random generation sequence.
        generate_tiny_coordinates(rng, n)

        demands = generate_tiny_demands(rng, n)

        print("-" * 60)
        print("Customers:", n)
        print("Random seed:", seed)

        # Test 1: Correct number of demands.
        assert len(demands) == n + 1

        print("Demand count test passed.")

        # Test 2: Depot demand must be zero.
        assert demands[0] == 0

        print("Depot demand test passed.")

        # Test 3: All demands must be integers.
        assert all(
            type(demand) is int
            for demand in demands
        )

        print("Integer demand test passed.")

        # Test 4: Customer demand boundaries.
        assert all(
            MIN_DEMAND <= demand <= MAX_DEMAND
            for demand in demands[1:]
        )

        print("Demand boundary test passed.")

        # Test 5: Every individual customer
        # must fit within one vehicle.
        assert all(
            demand <= VEHICLE_CAPACITY
            for demand in demands[1:]
        )

        print("Individual capacity test passed.")

        # Test 6: Reproducibility.
        second_rng = random.Random(seed)

        generate_tiny_coordinates(
            second_rng, n
        )

        second_demands = generate_tiny_demands(
            second_rng, n
        )

        assert demands == second_demands

        print("Demand reproducibility test passed.")

        # Display generated demands and statistics.
        print("Demands:", demands)
        print("Total demand:", sum(demands))
        print("Minimum demand:", min(demands[1:]))
        print("Maximum demand:", max(demands[1:]))

        print(
            "Average demand:",
            round(sum(demands) / n, 2)
        )

    print("=" * 60)
    print("All tiny demand tests passed.")


def test_calculate_tiny_vehicle_limit() -> None:

    print("=" * 60)
    print("TINY INSTANCE VEHICLE LIMIT TESTS")
    print("=" * 60)

    # Test 1: Empty customer set.
    assert calculate_tiny_vehicle_limit([0]) == 0

    print("Empty instance test passed.")

    # Test 2: One customer.
    assert calculate_tiny_vehicle_limit(
        [0, 10]
    ) == 1

    print("Single customer test passed.")

    # Test 3: Exactly one full vehicle.
    assert calculate_tiny_vehicle_limit(
        [0, 10, 10]
    ) == 1

    print("Full capacity test passed.")

    # Test 4: Multiple full vehicles.
    assert calculate_tiny_vehicle_limit(
        [0, 10, 10, 10, 10]
    ) == 2

    print("Multiple vehicle test passed.")

    # Test 5: Aggregate capacity is not sufficient
    # to guarantee a feasible allocation.
    assert calculate_tiny_vehicle_limit(
        [0, 11, 11, 11]
    ) == 3

    print("Bin packing constraint test passed.")

    # Test 6: Reject an oversized customer demand.
    try:

        calculate_tiny_vehicle_limit([0, 21])

    except ValueError:

        print("Oversized demand test passed.")

    else:

        raise AssertionError(
            "Expected ValueError was not raised."
        )

    # Test all three actual tiny instances.
    for n in TINY_INSTANCE_SIZES:

        rng = random.Random(TEAM_SEED + n)

        generate_tiny_coordinates(rng, n)

        demands = generate_tiny_demands(rng, n)

        total_demand = sum(demands)

        lower_bound = math.ceil(
            total_demand / VEHICLE_CAPACITY
        )

        vehicle_limit = calculate_tiny_vehicle_limit(
            demands
        )

        print("-" * 60)
        print("Instance:", f"Tiny-{n}")
        print("Demands:", demands)
        print("Total demand:", total_demand)
        print("Theoretical lower bound:", lower_bound)
        print("FFD vehicle limit:", vehicle_limit)

        # Test 7: The number of vehicles cannot
        # be below the theoretical lower bound.
        assert vehicle_limit >= lower_bound

        print("Fleet lower bound test passed.")

        # Test 8: Total vehicle capacity must
        # cover the total customer demand.
        assert (
            vehicle_limit * VEHICLE_CAPACITY
            >= total_demand
        )

        print("Aggregate capacity test passed.")

        # Test 9: Never require more vehicles
        # than the number of customers.
        assert vehicle_limit <= n

        print("Fleet upper bound test passed.")

        # Test 10: Verify the expected fleet size
        # for our three official instances.
        expected_limits = {
            7: 2,
            8: 3,
            9: 2
        }

        assert vehicle_limit == expected_limits[n]

        print("Expected fleet size test passed.")

        print(
            "Available fleet capacity:",
            vehicle_limit * VEHICLE_CAPACITY
        )

        print(
            "Spare capacity:",
            vehicle_limit * VEHICLE_CAPACITY
            - total_demand
        )

    print("=" * 60)
    print("All tiny vehicle limit tests passed.")

def test_build_tiny_distance_matrix() -> None:

    print("=" * 60)
    print("TINY INSTANCE DISTANCE MATRIX TESTS")
    print("=" * 60)

    # Test 1: A manually verifiable example.
    example_coordinates = [
        (0.0, 0.0),
        (3.0, 0.0),
        (0.0, 4.0)
    ]

    expected_matrix = [
        [0.0, 3.0, 4.0],
        [3.0, 0.0, 5.0],
        [4.0, 5.0, 0.0]
    ]

    assert build_tiny_distance_matrix(
        example_coordinates
    ) == expected_matrix

    print("Manual distance calculation test passed.")


    # Test 2: A depot-only instance.
    assert build_tiny_distance_matrix(
        [(50.0, 50.0)]
    ) == [[0.0]]

    print("Single node matrix test passed.")


    # Test all three official tiny instances.
    for n in TINY_INSTANCE_SIZES:

        rng = random.Random(TEAM_SEED + n)

        coordinates = generate_tiny_coordinates(
            rng, n
        )

        distances = build_tiny_distance_matrix(
            coordinates
        )

        num_nodes = n + 1

        print("-" * 60)
        print("Instance:", f"Tiny-{n}")

        # Test 3: Correct matrix dimensions.
        assert len(distances) == num_nodes

        assert all(
            len(row) == num_nodes
            for row in distances
        )

        print("Matrix dimension test passed.")


        # Test 4: Zero diagonal.
        assert all(
            distances[i][i] == 0.0
            for i in range(num_nodes)
        )

        print("Zero diagonal test passed.")


        # Test 5: Matrix symmetry.
        for i in range(num_nodes):

            for j in range(num_nodes):

                assert (
                    distances[i][j]
                    == distances[j][i]
                )

        print("Matrix symmetry test passed.")


        # Test 6: Non-negative distances.
        assert all(
            distance >= 0.0
            for row in distances
            for distance in row
        )

        print("Non-negative distance test passed.")


        # Test 7: Distinct locations must have
        # strictly positive distances.
        for i in range(num_nodes):

            for j in range(num_nodes):

                if i != j:

                    assert distances[i][j] > 0.0

        print("Positive distance test passed.")


        # Test 8: Independently calculate all distances.
        for i in range(num_nodes):

            for j in range(num_nodes):

                expected_distance = math.dist(
                    coordinates[i],
                    coordinates[j]
                )

                assert math.isclose(
                    distances[i][j],
                    expected_distance,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                )

        print("Independent distance verification passed.")


        # Test 9: Exhaustive triangle inequality.
        triangle_checks = 0

        for i in range(num_nodes):

            for j in range(num_nodes):

                for k in range(num_nodes):

                    assert (
                        distances[i][k]
                        <= distances[i][j]
                        + distances[j][k]
                        + 1e-9
                    )

                    triangle_checks += 1

        print("Triangle inequality test passed.")

        print(
            "Triangle inequality checks:",
            triangle_checks
        )


        # Test 10: Matrix reproducibility.
        second_matrix = build_tiny_distance_matrix(
            coordinates
        )

        assert distances == second_matrix

        print("Matrix reproducibility test passed.")


        # Display matrix information.
        print(
            "Matrix dimensions:",
            f"{num_nodes} x {num_nodes}"
        )

        print(
            "Matrix elements:",
            num_nodes ** 2
        )

        print(
            "Maximum distance:",
            round(
                max(max(row) for row in distances),
                2
            )
        )

        print(
            "Depot distances:",
            [
                round(distance, 2)
                for distance in distances[0]
            ]
        )

    print("=" * 60)
    print("All tiny distance matrix tests passed.")

def test_generate_tiny_instance() -> None:

    print("=" * 60)
    print("COMPLETE TINY INSTANCE TESTS")
    print("=" * 60)

    expected_demands = {
        7: [0, 7, 7, 5, 3, 1, 8, 8],
        8: [0, 9, 8, 1, 4, 9, 5, 2, 4],
        9: [0, 4, 2, 9, 1, 2, 2, 2, 10, 3]
    }

    expected_vehicle_limits = {
        7: 2,
        8: 3,
        9: 2
    }

    for n in TINY_INSTANCE_SIZES:

        instance = generate_tiny_instance(n)

        print("-" * 60)
        print("Instance:", instance.name)

        # Test 1: Correct data structure.
        assert isinstance(instance, Instance)

        print("Instance type test passed.")


        # Test 2: Correct instance name.
        assert instance.name == (
            f"Tiny-{n}-{TEAM_SEED + n}"
        )

        print("Instance name test passed.")


        # Test 3: Correct customer count.
        assert instance.n == n

        print("Customer count test passed.")


        # Test 4: Correct coordinate count.
        assert len(instance.coordinates) == n + 1

        assert instance.coordinates[0] == DEPOT

        print("Coordinate verification passed.")


        # Test 5: Correct demand count.
        assert len(instance.demands) == n + 1

        assert instance.demands[0] == 0

        print("Demand count test passed.")


        # Test 6: Verify previously tested demands.
        assert (
            instance.demands
            == expected_demands[n]
        )

        print("Expected demand verification passed.")


        # Test 7: Correct vehicle capacity.
        assert (
            instance.capacity
            == VEHICLE_CAPACITY
        )

        print("Vehicle capacity test passed.")


        # Test 8: Correct vehicle limit.
        assert (
            instance.vehicle_limit
            == expected_vehicle_limits[n]
        )

        print("Vehicle limit test passed.")


        # Test 9: Correct distance matrix dimensions.
        assert len(instance.distances) == n + 1

        assert all(
            len(row) == n + 1
            for row in instance.distances
        )

        print("Distance matrix dimension test passed.")


        # Test 10: Verify the complete distance matrix.
        assert (
            instance.distances
            == build_tiny_distance_matrix(
                instance.coordinates
            )
        )

        print("Distance matrix verification passed.")


        # Test 11: Optimal cost is not yet known.
        assert instance.bks is None

        print("Initial BKS test passed.")


        # Test 12: Complete instance reproducibility.
        second_instance = generate_tiny_instance(n)

        assert instance == second_instance

        print("Instance reproducibility test passed.")


        # Test 13: Verify that the generator does not
        # modify Python's global random state.
        previous_state = random.getstate()

        generate_tiny_instance(n)

        assert random.getstate() == previous_state

        print("Random state isolation test passed.")


        # Test 14: A different base seed generates
        # a different customer distribution.
        alternative_instance = generate_tiny_instance(
            n,
            base_seed=TEAM_SEED + 100
        )

        assert (
            alternative_instance.coordinates
            != instance.coordinates
        )

        print("Alternative seed test passed.")


        # Display the generated instance information.
        print("Customers:", instance.n)
        print("Total demand:", sum(instance.demands))
        print("Vehicle capacity:", instance.capacity)
        print("Vehicle limit:", instance.vehicle_limit)
        print("BKS:", instance.bks)

        print(
            "Distance matrix:",
            f"{n + 1} x {n + 1}"
        )


    # Test 15: Unsupported instance sizes.
    for invalid_n in (0, 1, 6, 10, 100):

        try:

            generate_tiny_instance(invalid_n)

        except ValueError:

            pass

        else:

            raise AssertionError(
                f"Invalid size accepted: {invalid_n}"
            )

    print("-" * 60)
    print("Invalid instance size tests passed.")

    print("=" * 60)
    print("All complete tiny instance tests passed.")

def test_tiny_instance_persistence() -> None:

    print("=" * 60)
    print("TINY INSTANCE JSON PERSISTENCE TESTS")
    print("=" * 60)

    # Create a temporary directory so that testing
    # does not modify our permanent project datasets.
    with tempfile.TemporaryDirectory() as temp_dir:

        for n in TINY_INSTANCE_SIZES:

            original_instance = generate_tiny_instance(n)

            filepath = (
                Path(temp_dir)
                / "tiny"
                / f"{original_instance.name}.json"
            )

            print("-" * 60)
            print("Instance:", original_instance.name)

            # Save the generated instance.
            save_tiny_instance(
                original_instance,
                str(filepath)
            )

            # Test 1: Verify file creation.
            assert filepath.exists()

            print("File creation test passed.")


            # Test 2: Verify directory creation.
            assert filepath.parent.is_dir()

            print("Directory creation test passed.")


            # Test 3: Verify that the file is not empty.
            assert filepath.stat().st_size > 0

            print("Non-empty file test passed.")


            # Test 4: Verify valid JSON content.
            with open(
                filepath,
                "r",
                encoding="utf-8"
            ) as file:

                json_data = json.load(file)

            assert isinstance(json_data, dict)

            print("JSON format test passed.")


            # Test 5: Verify required fields.
            expected_fields = {
                "name",
                "n",
                "coordinates",
                "demands",
                "capacity",
                "vehicle_limit",
                "distances",
                "bks"
            }

            assert set(json_data.keys()) == expected_fields

            print("JSON field verification passed.")


            # Load the saved instance.
            loaded_instance = load_tiny_instance(
                str(filepath)
            )


            # Test 6: Correct reconstructed data type.
            assert isinstance(
                loaded_instance,
                Instance
            )

            print("Loaded instance type test passed.")


            # Test 7: Instance name preservation.
            assert (
                loaded_instance.name
                == original_instance.name
            )

            print("Instance name preservation passed.")


            # Test 8: Coordinate preservation.
            assert (
                loaded_instance.coordinates
                == original_instance.coordinates
            )

            print("Coordinate preservation passed.")


            # Test 9: Coordinate tuple reconstruction.
            assert all(
                isinstance(point, tuple)
                for point in loaded_instance.coordinates
            )

            print("Coordinate tuple reconstruction passed.")


            # Test 10: Demand preservation.
            assert (
                loaded_instance.demands
                == original_instance.demands
            )

            print("Demand preservation passed.")


            # Test 11: Vehicle capacity preservation.
            assert (
                loaded_instance.capacity
                == original_instance.capacity
            )

            print("Capacity preservation passed.")


            # Test 12: Vehicle limit preservation.
            assert (
                loaded_instance.vehicle_limit
                == original_instance.vehicle_limit
            )

            print("Vehicle limit preservation passed.")


            # Test 13: Exact distance matrix preservation.
            assert (
                loaded_instance.distances
                == original_instance.distances
            )

            print("Distance matrix preservation passed.")


            # Test 14: BKS preservation.
            assert (
                loaded_instance.bks
                == original_instance.bks
            )

            print("BKS preservation passed.")


            # Test 15: Complete instance equality.
            assert (
                loaded_instance
                == original_instance
            )

            print("Complete instance equality passed.")

            print(
                "JSON file size:",
                filepath.stat().st_size,
                "bytes"
            )

            print(
                "Save/load equality:",
                loaded_instance == original_instance
            )

    # Test 16: Temporary files must be cleaned up.
    assert not Path(temp_dir).exists()

    print("-" * 60)
    print("Temporary directory cleanup passed.")

    print("=" * 60)
    print("All tiny instance persistence tests passed.")

if __name__ == "__main__":
    test_generate_tiny_coordinates()
    test_generate_tiny_demands()
    test_calculate_tiny_vehicle_limit()
    test_build_tiny_distance_matrix()
    test_generate_tiny_instance()
    test_tiny_instance_persistence()