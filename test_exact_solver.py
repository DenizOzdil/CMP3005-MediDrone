
import math
import time

from pathlib import Path
from itertools import permutations

from src.instance import Instance
from src.solution import Solution
from src.validator import (
    calculate_route_cost,
    calculate_route_load
)

from src.tiny_generator import (
    TEAM_SEED,
    TINY_INSTANCE_SIZES,
    load_tiny_instance
)



from src.exact_solver import (
    customer_to_bit,
    customers_to_mask,
    mask_to_customers,
    calculate_subset_demands,
    identify_feasible_subsets,
    held_karp_dp,
    calculate_optimal_route_costs,
    reconstruct_optimal_route,
    fleet_partition_dp,
    reconstruct_optimal_partition,
    solve_exact_cvrp
)

def test_bitmask_utilities() -> None:

    print("=" * 60)
    print("EXACT SOLVER BITMASK TESTS")
    print("=" * 60)

    # Test 1: Individual customer bits.
    assert customer_to_bit(1) == 1
    assert customer_to_bit(2) == 2
    assert customer_to_bit(3) == 4
    assert customer_to_bit(4) == 8
    assert customer_to_bit(9) == 256

    print("Individual customer bit tests passed.")


    # Test 2: Empty customer subset.
    assert customers_to_mask([]) == 0

    print("Empty subset test passed.")


    # Test 3: Single customer subset.
    assert customers_to_mask([3]) == 4

    print("Single customer subset test passed.")


    # Test 4: Multiple customer subset.
    assert customers_to_mask([1, 3]) == 5

    print("Multiple customer subset test passed.")


    # Test 5: Complete customer subset.
    assert customers_to_mask(
        [1, 2, 3, 4]
    ) == 15

    print("Complete subset test passed.")


    # Test 6: Customer order does not matter.
    assert (
        customers_to_mask([1, 3])
        == customers_to_mask([3, 1])
    )

    print("Customer order independence test passed.")


    # Test 7: Duplicate customers do not
    # change the represented subset.
    assert customers_to_mask(
        [1, 1, 3]
    ) == 5

    print("Duplicate customer bit test passed.")


    # Test 8: Convert masks into customer lists.
    assert mask_to_customers(0, 4) == []
    assert mask_to_customers(5, 4) == [1, 3]

    assert mask_to_customers(
        15, 4
    ) == [1, 2, 3, 4]

    print("Mask conversion tests passed.")


    # Test 9: Reject the depot as a customer.
    try:

        customer_to_bit(0)

    except ValueError:

        print("Depot rejection test passed.")

    else:

        raise AssertionError(
            "Depot was incorrectly accepted."
        )


    # Test 10: Reject invalid masks.
    for invalid_mask in (-1, 16):

        try:

            mask_to_customers(
                invalid_mask, 4
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid bitmask was accepted."
            )

    print("Invalid mask rejection tests passed.")


    # Test 11: Exhaustively test every subset
    # of our three tiny instance sizes.
    total_checks = 0

    for n in (7, 8, 9):

        checks = 0

        for mask in range(1 << n):

            customers = mask_to_customers(
                mask, n
            )

            reconstructed_mask = (
                customers_to_mask(customers)
            )

            assert reconstructed_mask == mask

            assert (
                len(customers)
                == mask.bit_count()
            )

            checks += 1

        total_checks += checks

        print("-" * 60)
        print("Customers:", n)
        print("Subsets verified:", checks)

    print("-" * 60)
    print("Total subsets verified:", total_checks)

    assert total_checks == 896

    print("=" * 60)
    print("All bitmask utility tests passed.")


def test_calculate_subset_demands() -> None:

    print("=" * 60)
    print("EXACT SOLVER SUBSET DEMAND TESTS")
    print("=" * 60)

    # Locate our permanent tiny datasets.
    project_root = Path(__file__).resolve().parent

    total_checks = 0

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

        subset_demands = calculate_subset_demands(
            instance
        )

        print("-" * 60)
        print("Instance:", instance.name)

        # Test 1: Correct table dimensions.
        assert len(subset_demands) == (1 << n)

        print("Subset table size test passed.")


        # Test 2: Empty subset demand.
        assert subset_demands[0] == 0

        print("Empty subset demand test passed.")


        # Test 3: Single customer subset demands.
        for customer in range(1, n + 1):

            mask = customer_to_bit(customer)

            assert (
                subset_demands[mask]
                == instance.demands[customer]
            )

        print("Single customer demand tests passed.")


        # Test 4: Complete customer subset demand.
        full_mask = (1 << n) - 1

        assert (
            subset_demands[full_mask]
            == sum(instance.demands)
        )

        print("Complete subset demand test passed.")


        # Test 5: Independently verify every subset
        # using direct summation.
        checks = 0

        for mask in range(1 << n):

            customers = mask_to_customers(
                mask, n
            )

            expected_demand = sum(
                instance.demands[customer]
                for customer in customers
            )

            assert (
                subset_demands[mask]
                == expected_demand
            )

            checks += 1

        total_checks += checks

        print(
            "Independent subset demand verification passed."
        )

        print("Subsets verified:", checks)

        print(
            "Complete subset demand:",
            subset_demands[full_mask]
        )


        # Test 6: Reproducibility.
        assert (
            calculate_subset_demands(instance)
            == subset_demands
        )

        print("Demand table reproducibility passed.")

    print("-" * 60)
    print("Total subsets verified:", total_checks)

    assert total_checks == 896

    print("=" * 60)
    print("All subset demand tests passed.")

def test_identify_feasible_subsets() -> None:

    print("=" * 60)
    print("EXACT SOLVER FEASIBLE SUBSET TESTS")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent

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

        subset_demands = calculate_subset_demands(
            instance
        )

        feasible_subsets = identify_feasible_subsets(
            instance,
            subset_demands
        )

        print("-" * 60)
        print("Instance:", instance.name)

        # Test 1: Correct table dimensions.
        assert len(feasible_subsets) == (1 << n)

        print("Feasibility table size test passed.")


        # Test 2: Empty subset must be feasible.
        assert feasible_subsets[0] is True

        print("Empty subset feasibility test passed.")


        # Test 3: Every individual customer
        # must fit into a vehicle.
        for customer in range(1, n + 1):

            mask = customer_to_bit(customer)

            assert feasible_subsets[mask] is True

        print("Singleton feasibility tests passed.")


        # Test 4: Independently verify feasibility
        # of every possible subset.
        for mask in range(1 << n):

            customers = mask_to_customers(
                mask, n
            )

            actual_demand = sum(
                instance.demands[customer]
                for customer in customers
            )

            expected_feasibility = (
                actual_demand <= instance.capacity
            )

            assert (
                feasible_subsets[mask]
                == expected_feasibility
            )

        print(
            "Independent feasibility verification passed."
        )


        # Test 5: The complete customer set exceeds
        # the capacity of a single vehicle.
        full_mask = (1 << n) - 1

        assert feasible_subsets[full_mask] is False

        print("Full subset infeasibility test passed.")


        # Count feasible and infeasible subsets.
        feasible_count = sum(feasible_subsets)

        infeasible_count = (
            len(feasible_subsets)
            - feasible_count
        )

        print("Total subsets:", len(feasible_subsets))

        print(
            "Feasible subsets including empty:",
            feasible_count
        )

        print(
            "Feasible non-empty subsets:",
            feasible_count - 1
        )

        print(
            "Infeasible subsets:",
            infeasible_count
        )

        print(
            "Feasible subset percentage:",
            round(
                feasible_count
                / len(feasible_subsets)
                * 100,
                2
            )
        )

    print("=" * 60)
    print("All feasible subset tests passed.")

def test_held_karp_manual() -> None:

    print("=" * 60)
    print("HELD-KARP MANUAL TESTS")
    print("=" * 60)

    # Construct an instance with known distances.
    instance = Instance(
        name="Held-Karp-Manual",
        n=3,
        coordinates=[
            (0.0, 0.0),
            (3.0, 0.0),
            (0.0, 4.0),
            (3.0, 4.0)
        ],
        demands=[0, 4, 3, 2],
        capacity=10,
        vehicle_limit=1,
        distances=[
            [0.0, 3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0, 4.0],
            [4.0, 5.0, 0.0, 3.0],
            [5.0, 4.0, 3.0, 0.0]
        ],
        bks=None
    )

    subset_demands = calculate_subset_demands(
        instance
    )

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    # Test 1: Correct table dimensions.
    assert len(dp) == 8
    assert len(parent) == 8

    assert all(len(row) == 4 for row in dp)
    assert all(len(row) == 4 for row in parent)

    print("DP table dimension test passed.")

    # Test 2: Empty path.
    assert dp[0][0] == 0.0

    print("Empty path test passed.")

    # Test 3: Singleton base cases.
    assert dp[1][1] == 3.0
    assert dp[2][2] == 4.0
    assert dp[4][3] == 5.0

    assert parent[1][1] == 0
    assert parent[2][2] == 0
    assert parent[4][3] == 0

    print("Singleton base case tests passed.")

    # Test 4: Two-customer states.
    assert dp[3][1] == 9.0
    assert dp[3][2] == 8.0

    print("Two-customer state tests passed.")

    # Test 5: Three-customer states.
    assert dp[7][1] == 11.0
    assert dp[7][2] == 10.0
    assert dp[7][3] == 11.0

    print("Three-customer state tests passed.")

    # Test 6: Optimal predecessors.
    assert parent[7][1] == 3
    assert parent[7][2] == 3
    assert parent[7][3] == 2

    print("Optimal predecessor tests passed.")

    # Test 7: Invalid endpoint states.
    assert math.isinf(dp[5][2])
    assert math.isinf(dp[2][1])
    assert math.isinf(dp[7][0])

    print("Invalid endpoint tests passed.")

    # Test 8: Capacity pruning.
    instance.capacity = 5

    subset_demands = calculate_subset_demands(
        instance
    )

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    restricted_dp, restricted_parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    # Customers 1 and 2 have total demand 7.
    assert feasible_subsets[3] is False

    assert all(
        math.isinf(cost)
        for cost in restricted_dp[3]
    )

    assert all(
        predecessor == -1
        for predecessor in restricted_parent[3]
    )

    print("Capacity pruning test passed.")

    # Customers 2 and 3 have total demand 5.
    assert feasible_subsets[6] is True

    assert restricted_dp[6][2] == 8.0
    assert restricted_dp[6][3] == 7.0

    print("Exact capacity boundary test passed.")

    print("=" * 60)
    print("All Held-Karp manual tests passed.")

def test_held_karp_tiny_instances() -> None:

    print("=" * 60)
    print("HELD-KARP TINY INSTANCE TESTS")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent

    total_verified_states = 0
    total_verified_subsets = 0
    total_permutations = 0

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

        subset_demands = calculate_subset_demands(
            instance
        )

        feasible_subsets = identify_feasible_subsets(
            instance,
            subset_demands
        )

        dp, parent = held_karp_dp(
            instance,
            feasible_subsets
        )

        print("-" * 60)
        print("Instance:", instance.name)

        verified_states = 0
        verified_subsets = 0
        permutation_count = 0
        skipped_subsets = 0

        # Independently examine every subset.
        for mask in range(1, 1 << n):

            # Verify that overloaded subsets
            # were correctly excluded.
            if not feasible_subsets[mask]:

                assert all(
                    math.isinf(cost)
                    for cost in dp[mask]
                )

                assert all(
                    predecessor == -1
                    for predecessor in parent[mask]
                )

                skipped_subsets += 1

                continue

            customers = mask_to_customers(mask, n)

            # Brute-force optimal partial path costs
            # for every possible final customer.
            brute_force_costs = [
                math.inf
            ] * (n + 1)

            # Enumerate every visiting order.
            for order in permutations(customers):

                cost = instance.distances[0][order[0]]

                # Calculate the complete partial
                # path cost independently.
                for i in range(len(order) - 1):

                    cost += instance.distances[
                        order[i]
                    ][order[i + 1]]

                last = order[-1]

                # Retain the cheapest path
                # ending at this customer.
                brute_force_costs[last] = min(
                    brute_force_costs[last],
                    cost
                )

                permutation_count += 1

            # Compare Held-Karp results against
            # independently calculated optimal costs.
            for customer in range(n + 1):

                expected = brute_force_costs[customer]

                actual = dp[mask][customer]

                if math.isinf(expected):

                    assert math.isinf(actual)

                    assert parent[mask][customer] == -1

                else:

                    assert math.isclose(
                        actual,
                        expected,
                        rel_tol=1e-9,
                        abs_tol=1e-9
                    )

                    # Verify the stored predecessor.
                    previous_mask = (
                        mask ^ customer_to_bit(customer)
                    )

                    predecessor = parent[mask][customer]

                    if previous_mask == 0:

                        assert predecessor == 0

                    else:

                        assert 1 <= predecessor <= n

                        assert (
                            previous_mask
                            & customer_to_bit(predecessor)
                        )

                    predecessor_cost = (
                        dp[previous_mask][predecessor]
                        + instance.distances[
                            predecessor
                        ][customer]
                    )

                    assert math.isclose(
                        actual,
                        predecessor_cost,
                        rel_tol=1e-9,
                        abs_tol=1e-9
                    )

                    verified_states += 1

            verified_subsets += 1

        total_verified_states += verified_states

        total_verified_subsets += verified_subsets

        total_permutations += permutation_count

        # Verify that every feasible non-empty
        # subset was examined.
        assert verified_subsets == (
            sum(feasible_subsets) - 1
        )

        assert (
            verified_subsets + skipped_subsets
            == (1 << n) - 1
        )

        print("Feasible subsets verified:", verified_subsets)

        print("Infeasible subsets skipped:", skipped_subsets)

        print("Optimal DP states verified:", verified_states)

        print("Brute-force permutations:", permutation_count)

        print("Independent optimality verification passed.")

        print("Predecessor verification passed.")

    print("-" * 60)

    print(
        "Total feasible subsets verified:",
        total_verified_subsets
    )

    print(
        "Total optimal DP states verified:",
        total_verified_states
    )

    print(
        "Total brute-force permutations:",
        total_permutations
    )

    assert total_verified_subsets == 527

    print("=" * 60)
    print("All Held-Karp tiny instance tests passed.")

def test_optimal_routes_manual() -> None:

    print("=" * 60)
    print("OPTIMAL ROUTE MANUAL TESTS")
    print("=" * 60)

    instance = Instance(
        name="Optimal-Route-Manual",
        n=3,
        coordinates=[
            (0.0, 0.0),
            (3.0, 0.0),
            (0.0, 4.0),
            (3.0, 4.0)
        ],
        demands=[0, 4, 3, 2],
        capacity=10,
        vehicle_limit=1,
        distances=[
            [0.0, 3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0, 4.0],
            [4.0, 5.0, 0.0, 3.0],
            [5.0, 4.0, 3.0, 0.0]
        ],
        bks=None
    )

    subset_demands = calculate_subset_demands(
        instance
    )

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    route_costs, route_endpoints = (
        calculate_optimal_route_costs(
            instance,
            feasible_subsets,
            dp
        )
    )

    # Test 1: Correct table dimensions.
    assert len(route_costs) == 8
    assert len(route_endpoints) == 8

    print("Route table dimensions passed.")

    # Test 2: Independently known optimal costs.
    expected_costs = [
        0.0,
        6.0,
        8.0,
        12.0,
        10.0,
        12.0,
        12.0,
        14.0
    ]

    assert route_costs == expected_costs

    print("Known optimal route costs passed.")

    # Test 3: Empty route reconstruction.
    assert reconstruct_optimal_route(
        0,
        route_endpoints,
        parent
    ) == []

    print("Empty route reconstruction passed.")

    # Test 4: Singleton route reconstruction.
    assert reconstruct_optimal_route(
        1,
        route_endpoints,
        parent
    ) == [1]

    print("Singleton route reconstruction passed.")

    # Test 5: Complete route reconstruction.
    route = reconstruct_optimal_route(
        7,
        route_endpoints,
        parent
    )

    assert route == [2, 3, 1]

    print("Complete route reconstruction passed.")

    # Test 6: Correct reconstructed route cost.
    assert calculate_route_cost(
        instance,
        route
    ) == 14.0

    print("Reconstructed route cost passed.")

    # Test 7: Correct reconstructed route load.
    assert calculate_route_load(
        instance,
        route
    ) == 9

    print("Reconstructed route load passed.")

    print("Optimal route:", route)
    print("Optimal route cost:", route_costs[7])

    # Test 8: Capacity-infeasible route.
    instance.capacity = 5

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    route_costs, route_endpoints = (
        calculate_optimal_route_costs(
            instance,
            feasible_subsets,
            dp
        )
    )

    assert math.isinf(route_costs[7])
    assert route_endpoints[7] == -1

    print("Infeasible route cost test passed.")

    # Test 9: Reject reconstruction of an
    # infeasible route.
    try:

        reconstruct_optimal_route(
            7,
            route_endpoints,
            parent
        )

    except ValueError:

        print("Infeasible route rejection passed.")

    else:

        raise AssertionError(
            "Infeasible route was reconstructed."
        )

    print("=" * 60)
    print("All optimal route manual tests passed.")

def test_optimal_routes_tiny_instances() -> None:

    print("=" * 60)
    print("OPTIMAL ROUTE TINY INSTANCE TESTS")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent

    total_verified_routes = 0
    total_permutations = 0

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

        subset_demands = calculate_subset_demands(
            instance
        )

        feasible_subsets = identify_feasible_subsets(
            instance,
            subset_demands
        )

        dp, parent = held_karp_dp(
            instance,
            feasible_subsets
        )

        route_costs, route_endpoints = (
            calculate_optimal_route_costs(
                instance,
                feasible_subsets,
                dp
            )
        )

        print("-" * 60)
        print("Instance:", instance.name)

        verified_routes = 0
        skipped_subsets = 0
        permutation_count = 0

        for mask in range(1, 1 << n):

            # Verify that infeasible subsets
            # have no valid complete route.
            if not feasible_subsets[mask]:

                assert math.isinf(route_costs[mask])
                assert route_endpoints[mask] == -1

                skipped_subsets += 1

                continue

            customers = mask_to_customers(
                mask, n
            )

            # Reconstruct the DP optimal route.
            route = reconstruct_optimal_route(
                mask,
                route_endpoints,
                parent
            )

            # Verify exact customer coverage.
            assert sorted(route) == customers

            assert len(route) == len(customers)

            assert len(route) == len(set(route))

            # Verify correct customer subset.
            assert customers_to_mask(route) == mask

            # Verify the final customer.
            assert route[-1] == route_endpoints[mask]

            # Verify route load using our
            # shared validator.
            route_load = calculate_route_load(
                instance,
                route
            )

            assert route_load == subset_demands[mask]

            assert route_load <= instance.capacity

            # Verify the reconstructed route cost.
            actual_cost = calculate_route_cost(
                instance,
                route
            )

            assert math.isclose(
                actual_cost,
                route_costs[mask],
                rel_tol=1e-9,
                abs_tol=1e-9
            )

            # Independently calculate the optimal
            # complete route cost by brute force.
            brute_force_best = math.inf

            for order in permutations(customers):

                # Travel from depot to first customer.
                cost = instance.distances[0][order[0]]

                # Travel between customers.
                for i in range(len(order) - 1):

                    cost += instance.distances[
                        order[i]
                    ][order[i + 1]]

                # Return from last customer to depot.
                cost += instance.distances[order[-1]][0]

                brute_force_best = min(
                    brute_force_best,
                    cost
                )

                permutation_count += 1

            # Verify global optimality for this
            # particular customer subset.
            assert math.isclose(
                route_costs[mask],
                brute_force_best,
                rel_tol=1e-9,
                abs_tol=1e-9
            )

            verified_routes += 1

        assert verified_routes == (
            sum(feasible_subsets) - 1
        )

        assert (
            verified_routes + skipped_subsets
            == (1 << n) - 1
        )

        total_verified_routes += verified_routes
        total_permutations += permutation_count

        print("Optimal routes verified:", verified_routes)
        print("Infeasible subsets skipped:", skipped_subsets)
        print("Brute-force permutations:", permutation_count)

        print("Route reconstruction verification passed.")
        print("Customer coverage verification passed.")
        print("Route capacity verification passed.")
        print("Independent route cost verification passed.")
        print("Independent route optimality verification passed.")

    print("-" * 60)

    print(
        "Total optimal routes verified:",
        total_verified_routes
    )

    print(
        "Total brute-force permutations:",
        total_permutations
    )

    assert total_verified_routes == 527
    assert total_permutations == 36518

    print("=" * 60)
    print("All optimal route tiny instance tests passed.")

def test_fleet_partition_manual() -> None:

    print("=" * 60)
    print("FLEET PARTITION MANUAL TESTS")
    print("=" * 60)

    instance = Instance(
        name="Fleet-Partition-Manual",
        n=3,
        coordinates=[
            (0.0, 0.0),
            (3.0, 0.0),
            (0.0, 4.0),
            (3.0, 4.0)
        ],
        demands=[0, 4, 3, 2],
        capacity=10,
        vehicle_limit=3,
        distances=[
            [0.0, 3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0, 4.0],
            [4.0, 5.0, 0.0, 3.0],
            [5.0, 4.0, 3.0, 0.0]
        ],
        bks=None
    )

    subset_demands = calculate_subset_demands(
        instance
    )

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    route_costs, route_endpoints = (
        calculate_optimal_route_costs(
            instance,
            feasible_subsets,
            dp
        )
    )

    partition_dp, partition_parent = (
        fleet_partition_dp(
            instance,
            route_costs
        )
    )

    full_mask = (1 << instance.n) - 1

    # Test 1: Correct table dimensions.
    assert len(partition_dp) == 4

    assert len(partition_parent) == 4

    assert all(
        len(row) == 8
        for row in partition_dp
    )

    assert all(
        len(row) == 8
        for row in partition_parent
    )

    print("Partition table dimensions passed.")


    # Test 2: Zero customers and zero vehicles.
    assert partition_dp[0][0] == 0.0

    print("Empty partition base case passed.")


    # Test 3: Non-empty customers cannot
    # be served by zero vehicles.
    assert all(
        math.isinf(partition_dp[0][mask])
        for mask in range(1, 8)
    )

    print("Zero vehicle constraint passed.")


    # Test 4: Positive numbers of non-empty
    # vehicles cannot serve an empty set.
    assert all(
        math.isinf(partition_dp[k][0])
        for k in range(1, 4)
    )

    print("Empty customer constraint passed.")


    # Test 5: Serving all customers with one vehicle.
    assert partition_dp[1][full_mask] == 14.0

    print("Single vehicle optimum passed.")


    # Test 6: Serving all customers with two vehicles.
    assert partition_dp[2][full_mask] == 18.0

    print("Two vehicle optimum passed.")


    # Test 7: Serving all customers with three vehicles.
    assert partition_dp[3][full_mask] == 24.0

    print("Three vehicle optimum passed.")


    # Test 8: Cannot create two non-empty
    # routes from one customer.
    assert math.isinf(partition_dp[2][1])

    print("Non-empty route constraint passed.")


    # Test 9: At most three vehicles.
    best_cost = min(
        partition_dp[k][full_mask]
        for k in range(4)
    )

    assert best_cost == 14.0

    print("At-most-K vehicle optimization passed.")


    print("-" * 60)
    print("Original vehicle capacity:", instance.capacity)

    for k in range(1, 4):

        print(
            f"Optimal cost using {k} vehicles:",
            partition_dp[k][full_mask]
        )


    # Reduce capacity so that a single vehicle
    # cannot serve all customers.
    instance.capacity = 5

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    route_costs, route_endpoints = (
        calculate_optimal_route_costs(
            instance,
            feasible_subsets,
            dp
        )
    )

    partition_dp, partition_parent = (
        fleet_partition_dp(
            instance,
            route_costs
        )
    )

    # Test 10: A single vehicle is now infeasible.
    assert math.isinf(
        partition_dp[1][full_mask]
    )

    print("Single vehicle infeasibility passed.")


    # Test 11: Two vehicles remain feasible.
    assert partition_dp[2][full_mask] == 18.0

    print("Capacity-constrained optimum passed.")


    # Test 12: Three singleton routes.
    assert partition_dp[3][full_mask] == 24.0

    print("Singleton partition optimum passed.")


    # Test 13: Verify selected optimal subset.
    #
    # Customer 1 must be served alone, because
    # combining it with another customer would
    # exceed the vehicle capacity.
    selected_mask = (
        partition_parent[2][full_mask]
    )

    assert selected_mask == 1

    remaining_mask = full_mask ^ selected_mask

    assert remaining_mask == 6

    print("Partition predecessor verification passed.")


    # Test 14: Restrict fleet to one vehicle.
    instance.vehicle_limit = 1

    restricted_dp, restricted_parent = (
        fleet_partition_dp(
            instance,
            route_costs
        )
    )

    assert len(restricted_dp) == 2

    assert math.isinf(
        restricted_dp[1][full_mask]
    )

    print("Fleet limit enforcement passed.")


    print("=" * 60)
    print("All fleet partition manual tests passed.")

def test_partition_reconstruction() -> None:

    print("=" * 60)
    print("PARTITION RECONSTRUCTION TESTS")
    print("=" * 60)

    # Construct a manually verifiable
    # partition parent table.
    partition_parent = [
        [-1] * 8
        for _ in range(3)
    ]

    partition_parent[0][0] = 0

    # Customers 2 and 3 use one vehicle.
    partition_parent[1][6] = 6

    # Customer 1 uses the other vehicle.
    partition_parent[2][7] = 1

    # Test 1: Empty partition.
    assert reconstruct_optimal_partition(
        0,
        0,
        partition_parent
    ) == []

    print("Empty partition reconstruction passed.")

    # Test 2: Single route partition.
    assert reconstruct_optimal_partition(
        6,
        1,
        partition_parent
    ) == [6]

    print("Single route partition passed.")

    # Test 3: Multiple route partition.
    route_masks = reconstruct_optimal_partition(
        7,
        2,
        partition_parent
    )

    assert route_masks == [1, 6]

    print("Multiple route partition passed.")

    # Test 4: Verify complete customer coverage.
    combined_mask = 0

    for mask in route_masks:

        # Selected subsets must not overlap.
        assert (combined_mask & mask) == 0

        combined_mask |= mask

    assert combined_mask == 7

    print("Partition customer coverage passed.")

    # Test 5: Reject undefined partition.
    try:

        reconstruct_optimal_partition(
            7,
            1,
            partition_parent
        )

    except ValueError:

        print("Invalid partition rejection passed.")

    else:

        raise AssertionError(
            "Invalid partition was accepted."
        )

    # Test 6: Reject incomplete partition.
    try:

        reconstruct_optimal_partition(
            7,
            0,
            partition_parent
        )

    except ValueError:

        print("Incomplete partition rejection passed.")

    else:

        raise AssertionError(
            "Incomplete partition was accepted."
        )

    print("=" * 60)
    print("All partition reconstruction tests passed.")

def test_exact_solver_manual() -> None:

    print("=" * 60)
    print("COMPLETE EXACT SOLVER MANUAL TESTS")
    print("=" * 60)

    instance = Instance(
        name="Exact-Solver-Manual",
        n=3,
        coordinates=[
            (0.0, 0.0),
            (3.0, 0.0),
            (0.0, 4.0),
            (3.0, 4.0)
        ],
        demands=[0, 4, 3, 2],
        capacity=10,
        vehicle_limit=3,
        distances=[
            [0.0, 3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0, 4.0],
            [4.0, 5.0, 0.0, 3.0],
            [5.0, 4.0, 3.0, 0.0]
        ],
        bks=None
    )

    # ==========================================
    # CASE 1: ONE VEHICLE IS OPTIMAL
    # ==========================================

    solution = solve_exact_cvrp(instance)

    assert isinstance(solution, Solution)
    assert solution.feasible is True
    assert solution.cost == 14.0
    assert len(solution.routes) == 1
    assert solution.route_loads == [9]
    assert sorted(solution.routes[0]) == [1, 2, 3]

    print("Solution data structure test passed.")
    print("Single vehicle optimality passed.")
    print("At-most-K vehicle constraint passed.")

    print("Routes:", solution.routes)
    print("Route loads:", solution.route_loads)
    print("Optimal cost:", solution.cost)

    # ==========================================
    # CASE 2: TWO VEHICLES ARE REQUIRED
    # ==========================================

    instance.capacity = 5

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is True
    assert solution.cost == 18.0
    assert len(solution.routes) == 2
    assert sorted(solution.route_loads) == [4, 5]

    visited = [
        customer
        for route in solution.routes
        for customer in route
    ]

    assert sorted(visited) == [1, 2, 3]

    print("-" * 60)
    print("Capacity-constrained optimality passed.")
    print("Multiple vehicle reconstruction passed.")
    print("Complete customer coverage passed.")

    print("Routes:", solution.routes)
    print("Route loads:", solution.route_loads)
    print("Optimal cost:", solution.cost)

    # ==========================================
    # CASE 3: THREE VEHICLES ARE REQUIRED
    # ==========================================

    instance.capacity = 4

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is True
    assert solution.cost == 24.0
    assert len(solution.routes) == 3

    assert all(
        len(route) == 1
        for route in solution.routes
    )

    print("-" * 60)
    print("Three vehicle optimality passed.")

    print("Routes:", solution.routes)
    print("Route loads:", solution.route_loads)
    print("Optimal cost:", solution.cost)

    # ==========================================
    # CASE 4: INSUFFICIENT VEHICLES
    # ==========================================

    instance.vehicle_limit = 2

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is False
    assert math.isinf(solution.cost)
    assert solution.routes == []
    assert solution.route_loads == []

    print("-" * 60)
    print("Insufficient fleet detection passed.")

    # ==========================================
    # CASE 5: OVERSIZED CUSTOMER DEMAND
    # ==========================================

    instance.capacity = 3
    instance.vehicle_limit = 3

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is False
    assert math.isinf(solution.cost)

    print("Oversized customer detection passed.")

    # ==========================================
    # CASE 6: ZERO AVAILABLE VEHICLES
    # ==========================================

    instance.capacity = 10
    instance.vehicle_limit = 0

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is False
    assert math.isinf(solution.cost)

    print("Zero available vehicle detection passed.")

    # ==========================================
    # CASE 7: EXCESS VEHICLE AVAILABILITY
    # ==========================================

    instance.vehicle_limit = 100

    solution = solve_exact_cvrp(instance)

    assert solution.feasible is True
    assert solution.cost == 14.0
    assert len(solution.routes) == 1

    print("Excess vehicle availability test passed.")

    # ==========================================
    # CASE 8: EMPTY CUSTOMER INSTANCE
    # ==========================================

    empty_instance = Instance(
        name="Empty-Exact-Instance",
        n=0,
        coordinates=[(0.0, 0.0)],
        demands=[0],
        capacity=10,
        vehicle_limit=0,
        distances=[[0.0]],
        bks=None
    )

    solution = solve_exact_cvrp(
        empty_instance
    )

    assert solution.feasible is True
    assert solution.cost == 0.0
    assert solution.routes == []
    assert solution.route_loads == []

    print("Empty customer instance passed.")

    # ==========================================
    # CASE 9: LARGE INSTANCE PROTECTION
    # ==========================================

    oversized_instance = Instance(
        name="Oversized-Exact-Instance",
        n=10,
        coordinates=[(0.0, 0.0)] * 11,
        demands=[0] + [1] * 10,
        capacity=10,
        vehicle_limit=2,
        distances=[
            [0.0] * 11
            for _ in range(11)
        ],
        bks=None
    )

    try:

        solve_exact_cvrp(
            oversized_instance
        )

    except ValueError:

        print("Exact solver size protection passed.")

    else:

        raise AssertionError(
            "Oversized instance was accepted."
        )

    print("=" * 60)
    print("All complete exact solver manual tests passed.")

def brute_force_cvrp(
    instance: Instance
) -> tuple[float, int, int]:

    n = instance.n

    # Protect against accidentally running brute
    # force on a large benchmark instance.
    if not 0 <= n <= 9:

        raise ValueError(
            "Brute-force verification supports "
            "at most 9 customers."
        )

    if n == 0:
        return 0.0, 1, 1

    best_cost = math.inf

    permutation_count = 0
    feasible_solution_count = 0

    demands = instance.demands
    distances = instance.distances

    capacity = instance.capacity
    vehicle_limit = instance.vehicle_limit

    # Enumerate every possible customer order.
    for order in permutations(range(1, n + 1)):

        permutation_count += 1

        def examine_splits(
            start: int,
            vehicles_used: int,
            total_cost: float
        ) -> None:

            nonlocal best_cost
            nonlocal feasible_solution_count

            # All customers have been assigned.
            if start == n:

                feasible_solution_count += 1

                if total_cost < best_cost:

                    best_cost = total_cost

                return

            # No additional vehicles are available.
            if vehicles_used >= vehicle_limit:

                return

            route_load = 0
            route_cost = 0.0

            previous = 0

            # Try every possible ending position
            # for the current vehicle route.
            for end in range(start, n):

                customer = order[end]

                route_load += demands[customer]

                # Stop extending this route if
                # vehicle capacity is exceeded.
                if route_load > capacity:

                    break

                # Extend the current route.
                route_cost += distances[
                    previous
                ][customer]

                previous = customer

                # Complete this route by
                # returning to the depot.
                complete_route_cost = (
                    route_cost
                    + distances[customer][0]
                )

                # Assign the remaining customers
                # to the remaining vehicles.
                examine_splits(
                    end + 1,
                    vehicles_used + 1,
                    total_cost + complete_route_cost
                )

        # Start with no assigned customers,
        # no vehicles and zero transportation cost.
        examine_splits(0, 0, 0.0)

    return (
        best_cost,
        permutation_count,
        feasible_solution_count
    )

def test_brute_force_cvrp_manual() -> None:

    print("=" * 60)
    print("BRUTE-FORCE CVRP MANUAL TESTS")
    print("=" * 60)

    instance = Instance(
        name="Brute-Force-Manual",
        n=3,
        coordinates=[
            (0.0, 0.0),
            (3.0, 0.0),
            (0.0, 4.0),
            (3.0, 4.0)
        ],
        demands=[0, 4, 3, 2],
        capacity=10,
        vehicle_limit=3,
        distances=[
            [0.0, 3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0, 4.0],
            [4.0, 5.0, 0.0, 3.0],
            [5.0, 4.0, 3.0, 0.0]
        ],
        bks=None
    )

    # Test 1: Different capacity constraints.
    expected_results = {
        10: 14.0,
        5: 18.0,
        4: 24.0
    }

    for capacity, expected_cost in (
        expected_results.items()
    ):

        instance.capacity = capacity

        brute_cost, orders, feasible_count = (
            brute_force_cvrp(instance)
        )

        exact_solution = solve_exact_cvrp(
            instance
        )

        assert brute_cost == expected_cost

        assert (
            exact_solution.cost
            == brute_cost
        )

        assert orders == math.factorial(
            instance.n
        )

        assert feasible_count > 0

        print("-" * 60)

        print("Capacity:", capacity)
        print("Expected optimum:", expected_cost)
        print("Brute-force optimum:", brute_cost)
        print("Dynamic programming optimum:",
              exact_solution.cost)

        print("Permutations examined:", orders)

        print(
            "Feasible representations:",
            feasible_count
        )

        print("Independent optimum comparison passed.")

    # Test 2: Insufficient fleet capacity.
    instance.capacity = 4
    instance.vehicle_limit = 2

    brute_cost, orders, feasible_count = (
        brute_force_cvrp(instance)
    )

    assert math.isinf(brute_cost)
    assert feasible_count == 0

    assert (
        solve_exact_cvrp(instance).feasible
        is False
    )

    print("-" * 60)
    print("Infeasible instance comparison passed.")

    # Test 3: Oversized customer.
    instance.capacity = 3
    instance.vehicle_limit = 3

    brute_cost, orders, feasible_count = (
        brute_force_cvrp(instance)
    )

    assert math.isinf(brute_cost)
    assert feasible_count == 0

    print("Oversized customer comparison passed.")

    print("=" * 60)
    print("All brute-force manual tests passed.")

def test_exact_solver_tiny_instances() -> None:

    print("=" * 60)
    print("OFFICIAL TINY INSTANCE OPTIMALITY TESTS")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent

    total_permutations = 0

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

        # ======================================
        # EXACT DYNAMIC PROGRAMMING SOLVER
        # ======================================

        start_time = time.perf_counter()

        solution = solve_exact_cvrp(instance)

        dp_runtime = (
            time.perf_counter() - start_time
        )

        # Verify solution feasibility.
        assert solution.feasible is True

        print("Solution feasibility passed.")

        # Verify the vehicle limit.
        assert (
            len(solution.routes)
            <= instance.vehicle_limit
        )

        print("Fleet limit verification passed.")

        # Verify complete customer coverage.
        visited = [
            customer
            for route in solution.routes
            for customer in route
        ]

        assert sorted(visited) == list(
            range(1, n + 1)
        )

        print("Customer coverage passed.")

        # Verify route capacities.
        assert all(
            load <= instance.capacity
            for load in solution.route_loads
        )

        assert sum(solution.route_loads) == sum(
            instance.demands
        )

        print("Route capacity verification passed.")

        # Display the optimal solution.
        for index, route in enumerate(
            solution.routes
        ):

            print(
                f"Vehicle {index + 1}:",
                [0] + route + [0]
            )

            print(
                "  Load:",
                solution.route_loads[index],
                "/",
                instance.capacity
            )

            print(
                "  Route cost:",
                f"{calculate_route_cost(instance, route):.8f}"
            )

        print(
            "DP optimal cost:",
            f"{solution.cost:.8f}"
        )

        print(
            "DP runtime:",
            f"{dp_runtime * 1000:.3f} ms"
        )

        # ======================================
        # INDEPENDENT BRUTE-FORCE VERIFICATION
        # ======================================

        print("Starting brute-force verification...")

        start_time = time.perf_counter()

        brute_cost, orders, feasible_count = (
            brute_force_cvrp(instance)
        )

        brute_runtime = (
            time.perf_counter() - start_time
        )

        total_permutations += orders

        # Ensure all customer permutations
        # were examined.
        assert orders == math.factorial(n)

        assert feasible_count > 0

        # Compare the independently calculated
        # globally optimal transportation costs.
        assert math.isclose(
            solution.cost,
            brute_cost,
            rel_tol=1e-9,
            abs_tol=1e-9
        )

        print(
            "Brute-force optimal cost:",
            f"{brute_cost:.8f}"
        )

        print(
            "Brute-force runtime:",
            f"{brute_runtime * 1000:.3f} ms"
        )

        print(
            "Permutations examined:",
            orders
        )

        print(
            "Feasible representations:",
            feasible_count
        )

        if dp_runtime > 0:

            speedup = (
                brute_runtime / dp_runtime
            )

            print(
                "Measured DP speedup:",
                f"{speedup:.2f}x"
            )

        print(
            "Absolute cost difference:",
            f"{abs(solution.cost - brute_cost):.12f}"
        )

        print("Global optimality verification passed.")

    print("-" * 60)

    print(
        "Total customer permutations examined:",
        total_permutations
    )

    assert total_permutations == 408240

    print("=" * 60)
    print("All official tiny instance optimality tests passed.")

if __name__ == "__main__":
    test_bitmask_utilities()
    test_calculate_subset_demands()
    test_identify_feasible_subsets()
    test_held_karp_manual()
    test_held_karp_tiny_instances()
    test_optimal_routes_manual()
    test_optimal_routes_tiny_instances()
    test_fleet_partition_manual()
    test_partition_reconstruction()
    test_exact_solver_manual()
    test_brute_force_cvrp_manual()
    test_exact_solver_tiny_instances()