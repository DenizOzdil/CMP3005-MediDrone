
import math

from src.instance import Instance
from src.solution import Solution

from src.validator import evaluate_solution


# ==========================================
# EXACT SOLVER CONFIGURATION
# ==========================================

# Restrict exact optimization to tiny instances
# because the computational complexity is exponential.
MAX_EXACT_CUSTOMERS = 9

def customer_to_bit(customer: int) -> int:

    # The depot is not represented in a bitmask.
    if customer < 1:
        raise ValueError(
            "Customer ID must be positive."
        )

    # Customer 1 corresponds to bit position 0.
    return 1 << (customer - 1)

def customers_to_mask(
    customers: list[int]
) -> int:

    # Begin with an empty customer subset.
    mask = 0

    # Add each customer using bitwise OR.
    for customer in customers:

        mask |= customer_to_bit(customer)

    return mask

def mask_to_customers(
    mask: int,
    n: int
) -> list[int]:

    # Reject invalid masks and customer counts.
    if n < 0 or mask < 0 or mask >= (1 << n):

        raise ValueError(
            "Invalid customer bitmask."
        )

    customers: list[int] = []

    # Examine every possible customer bit.
    for customer in range(1, n + 1):

        bit = customer_to_bit(customer)

        # Check whether this customer is present.
        if mask & bit:

            customers.append(customer)

    return customers

def calculate_subset_demands(
    instance: Instance
) -> list[int]:

    # Prevent accidental execution on large instances.
    if not 0 <= instance.n <= MAX_EXACT_CUSTOMERS:

        raise ValueError(
            "Instance exceeds exact solver size limit."
        )

    # Calculate the total number of possible subsets.
    num_subsets = 1 << instance.n

    # Initialize the subset demand table.
    # The empty subset has zero demand.
    subset_demands = [0] * num_subsets

    # Process every non-empty subset.
    for mask in range(1, num_subsets):

        # Extract the least significant set bit.
        lowest_bit = mask & -mask

        # Convert the bit into a customer ID.
        customer = lowest_bit.bit_length()

        # Remove the selected customer.
        previous_mask = mask ^ lowest_bit

        # Reuse the previously calculated demand.
        subset_demands[mask] = (
            subset_demands[previous_mask]
            + instance.demands[customer]
        )

    return subset_demands

def identify_feasible_subsets(
    instance: Instance,
    subset_demands: list[int]
) -> list[bool]:

    # Verify the expected number of subsets.
    num_subsets = 1 << instance.n

    if len(subset_demands) != num_subsets:

        raise ValueError(
            "Incorrect subset demand table size."
        )

    # Store whether each subset can be served
    # by a single vehicle.
    feasible_subsets = [
        False
    ] * num_subsets

    for mask in range(num_subsets):

        feasible_subsets[mask] = (
            subset_demands[mask]
            <= instance.capacity
        )

    return feasible_subsets

def held_karp_dp(
    instance: Instance,
    feasible_subsets: list[bool]
) -> tuple[list[list[float]], list[list[int]]]:

    n = instance.n

    # Prevent accidental exponential computation
    # on large instances.
    if not 0 <= n <= MAX_EXACT_CUSTOMERS:

        raise ValueError(
            "Instance exceeds exact solver size limit."
        )

    num_subsets = 1 << n

    # Verify the feasibility table dimensions.
    if len(feasible_subsets) != num_subsets:

        raise ValueError(
            "Incorrect feasibility table size."
        )

    # DP[mask][customer] stores the minimum cost
    # of a path starting at the depot, visiting
    # every customer in mask, and ending at customer.
    #
    # Infinity represents an unreachable state.
    dp = [
        [math.inf] * (n + 1)
        for _ in range(num_subsets)
    ]

    # Store the preceding customer for each state.
    #
    # -1 represents an undefined predecessor.
    parent = [
        [-1] * (n + 1)
        for _ in range(num_subsets)
    ]

    # The empty path begins at the depot.
    dp[0][0] = 0.0

    # ==========================================
    # BASE CASES
    # ==========================================

    for customer in range(1, n + 1):

        mask = customer_to_bit(customer)

        # Skip customers that cannot fit
        # into an individual vehicle.
        if not feasible_subsets[mask]:

            continue

        dp[mask][customer] = (
            instance.distances[0][customer]
        )

        # The previous node is the depot.
        parent[mask][customer] = 0

    # ==========================================
    # DYNAMIC PROGRAMMING RECURRENCE
    # ==========================================

    for mask in range(1, num_subsets):

        # Skip capacity-infeasible subsets.
        if not feasible_subsets[mask]:

            continue

        # Singleton subsets were initialized
        # in the base cases.
        if mask.bit_count() == 1:

            continue

        customers = mask_to_customers(mask, n)

        # Consider every possible final customer.
        for last in customers:

            last_bit = customer_to_bit(last)

            # Remove the final customer.
            previous_mask = mask ^ last_bit

            # Examine every possible predecessor.
            for previous in customers:

                if previous == last:

                    continue

                candidate_cost = (
                    dp[previous_mask][previous]
                    + instance.distances[previous][last]
                )

                # Update the state if this path
                # provides a lower transportation cost.
                if candidate_cost < dp[mask][last]:

                    dp[mask][last] = candidate_cost

                    # Remember the optimal predecessor.
                    parent[mask][last] = previous

    return dp, parent

def calculate_optimal_route_costs(
    instance: Instance,
    feasible_subsets: list[bool],
    dp: list[list[float]]
) -> tuple[list[float], list[int]]:

    n = instance.n

    # Protect against large instances.
    if not 0 <= n <= MAX_EXACT_CUSTOMERS:
        raise ValueError(
            "Instance exceeds exact solver size limit."
        )

    num_subsets = 1 << n

    # Verify input table dimensions.
    if len(feasible_subsets) != num_subsets:
        raise ValueError(
            "Incorrect feasibility table size."
        )

    if (
        len(dp) != num_subsets
        or any(len(row) != n + 1 for row in dp)
    ):
        raise ValueError(
            "Incorrect DP table dimensions."
        )

    # Store the optimal complete route cost
    # for each customer subset.
    route_costs = [math.inf] * num_subsets

    # Store the final customer of each
    # optimal complete route.
    route_endpoints = [-1] * num_subsets

    # An empty route has zero transportation cost.
    route_costs[0] = 0.0
    route_endpoints[0] = 0

    for mask in range(1, num_subsets):

        # Skip capacity-infeasible subsets.
        if not feasible_subsets[mask]:
            continue

        customers = mask_to_customers(mask, n)

        # Examine every possible final customer.
        for last in customers:

            # Complete the partial path by
            # returning to the depot.
            candidate_cost = (
                dp[mask][last]
                + instance.distances[last][0]
            )

            # Retain the cheapest complete route.
            if candidate_cost < route_costs[mask]:

                route_costs[mask] = candidate_cost
                route_endpoints[mask] = last

    return route_costs, route_endpoints

def reconstruct_optimal_route(
    mask: int,
    route_endpoints: list[int],
    parent: list[list[int]]
) -> list[int]:

    # Reject invalid subset masks.
    if not 0 <= mask < len(route_endpoints):
        raise ValueError(
            "Invalid route subset mask."
        )

    # The empty subset represents no route.
    if mask == 0:
        return []

    # Retrieve the optimal final customer.
    current = route_endpoints[mask]

    # An undefined endpoint means that
    # no feasible route exists.
    if current <= 0:
        raise ValueError(
            "Cannot reconstruct an infeasible route."
        )

    reversed_route: list[int] = []

    remaining_mask = mask

    # Follow the predecessor chain backwards.
    while remaining_mask != 0:

        # Verify that the current customer is
        # present in the remaining subset.
        if current <= 0:
            raise ValueError(
                "Invalid route predecessor."
            )

        current_bit = customer_to_bit(current)

        if not remaining_mask & current_bit:
            raise ValueError(
                "Invalid route predecessor chain."
            )

        # Add the current customer.
        reversed_route.append(current)

        # Retrieve the predecessor before
        # modifying the current subset.
        previous = parent[remaining_mask][current]

        # Remove the current customer.
        remaining_mask ^= current_bit

        # Continue with its predecessor.
        current = previous

    # A valid reconstruction must end
    # at the depot.
    if current != 0:
        raise ValueError(
            "Route reconstruction did not reach depot."
        )

    # Reverse the sequence to restore the
    # original visiting order.
    reversed_route.reverse()

    return reversed_route

def fleet_partition_dp(
    instance: Instance,
    route_costs: list[float]
) -> tuple[list[list[float]], list[list[int]]]:

    n = instance.n

    # Protect against large exact solver instances.
    if not 0 <= n <= MAX_EXACT_CUSTOMERS:

        raise ValueError(
            "Instance exceeds exact solver size limit."
        )

    if instance.vehicle_limit < 0:

        raise ValueError(
            "Vehicle limit cannot be negative."
        )

    # More than n non-empty routes are unnecessary.
    vehicle_limit = min(
        instance.vehicle_limit,
        n
    )

    num_subsets = 1 << n

    # Verify the route cost table dimensions.
    if len(route_costs) != num_subsets:

        raise ValueError(
            "Incorrect route cost table size."
        )

    # partition_dp[k][mask] stores the minimum
    # cost of serving exactly the customers in mask
    # using exactly k non-empty vehicle routes.
    partition_dp = [
        [math.inf] * num_subsets
        for _ in range(vehicle_limit + 1)
    ]

    # Store the selected route subset for
    # every optimal partition state.
    #
    # -1 represents an undefined selection.
    partition_parent = [
        [-1] * num_subsets
        for _ in range(vehicle_limit + 1)
    ]

    # Base case: zero customers, zero vehicles.
    partition_dp[0][0] = 0.0

    partition_parent[0][0] = 0

    # Process increasing numbers of vehicles.
    for k in range(1, vehicle_limit + 1):

        # Process every non-empty customer subset.
        for mask in range(1, num_subsets):

            # We cannot construct k non-empty routes
            # using fewer than k customers.
            if mask.bit_count() < k:

                continue

            # Require the selected route to contain
            # the lowest-numbered remaining customer.
            #
            # This eliminates equivalent partitions
            # caused by interchangeable vehicles.
            anchor_bit = mask & -mask

            # Enumerate every non-empty submask.
            submask = mask

            while submask:

                # Only consider subsets containing
                # the anchor customer.
                if submask & anchor_bit:

                    # Infinity indicates that this
                    # subset exceeds vehicle capacity
                    # or has no feasible route.
                    if math.isfinite(
                        route_costs[submask]
                    ):

                        # Remove the selected route
                        # from the current customer set.
                        remaining_mask = (
                            mask ^ submask
                        )

                        # Retrieve the optimal cost
                        # for the remaining customers.
                        remaining_cost = (
                            partition_dp[k - 1]
                            [remaining_mask]
                        )

                        candidate_cost = (
                            remaining_cost
                            + route_costs[submask]
                        )

                        # Retain the cheapest partition.
                        if (
                            candidate_cost
                            < partition_dp[k][mask]
                        ):

                            partition_dp[k][mask] = (
                                candidate_cost
                            )

                            # Remember the selected
                            # route for reconstruction.
                            partition_parent[k][mask] = (
                                submask
                            )

                # Generate the next submask.
                submask = (
                    (submask - 1) & mask
                )

    return partition_dp, partition_parent

def reconstruct_optimal_partition(
    full_mask: int,
    vehicles_used: int,
    partition_parent: list[list[int]]
) -> list[int]:

    # Verify the requested number of vehicles.
    if not 0 <= vehicles_used < len(partition_parent):

        raise ValueError(
            "Invalid number of vehicles."
        )

    # Verify the initial customer mask.
    if not 0 <= full_mask < len(
        partition_parent[vehicles_used]
    ):

        raise ValueError(
            "Invalid partition mask."
        )

    route_masks: list[int] = []

    remaining_mask = full_mask
    k = vehicles_used

    # Follow the partition parent table.
    while k > 0:

        # Retrieve the selected route subset.
        selected_mask = (
            partition_parent[k][remaining_mask]
        )

        # Each vehicle must serve a non-empty subset.
        if selected_mask <= 0:

            raise ValueError(
                "Invalid partition predecessor."
            )

        # Verify that the selected customers
        # belong to the remaining customer set.
        if (
            selected_mask & remaining_mask
        ) != selected_mask:

            raise ValueError(
                "Selected route is not a valid subset."
            )

        # Store the selected route.
        route_masks.append(selected_mask)

        # Remove its customers.
        remaining_mask ^= selected_mask

        # One vehicle has now been assigned.
        k -= 1

    # Every customer must have been assigned.
    if remaining_mask != 0:

        raise ValueError(
            "Partition reconstruction is incomplete."
        )

    return route_masks

def solve_exact_cvrp(
    instance: Instance
) -> Solution:

    # ==========================================
    # STEP 1: VALIDATE INSTANCE SIZE
    # ==========================================

    if not 0 <= instance.n <= MAX_EXACT_CUSTOMERS:

        raise ValueError(
            "Instance exceeds exact solver size limit."
        )

    if instance.vehicle_limit < 0:

        raise ValueError(
            "Vehicle limit cannot be negative."
        )

    # ==========================================
    # STEP 2: CALCULATE SUBSET DEMANDS
    # ==========================================

    subset_demands = calculate_subset_demands(
        instance
    )

    # ==========================================
    # STEP 3: IDENTIFY FEASIBLE SUBSETS
    # ==========================================

    feasible_subsets = identify_feasible_subsets(
        instance,
        subset_demands
    )

    # ==========================================
    # STEP 4: HELD-KARP DYNAMIC PROGRAMMING
    # ==========================================

    dp, parent = held_karp_dp(
        instance,
        feasible_subsets
    )

    # ==========================================
    # STEP 5: OPTIMAL COMPLETE ROUTE COSTS
    # ==========================================

    route_costs, route_endpoints = (
        calculate_optimal_route_costs(
            instance,
            feasible_subsets,
            dp
        )
    )

    # ==========================================
    # STEP 6: FLEET PARTITION OPTIMIZATION
    # ==========================================

    partition_dp, partition_parent = (
        fleet_partition_dp(
            instance,
            route_costs
        )
    )

    full_mask = (1 << instance.n) - 1

    # ==========================================
    # STEP 7: SELECT THE OPTIMAL FLEET SIZE
    # ==========================================

    best_cost = math.inf
    best_vehicle_count = -1

    for k in range(len(partition_dp)):

        candidate_cost = (
            partition_dp[k][full_mask]
        )

        if candidate_cost < best_cost:

            best_cost = candidate_cost
            best_vehicle_count = k

    # No feasible CVRP solution exists.
    if best_vehicle_count == -1:

        return Solution(
            routes=[],
            route_loads=[],
            cost=math.inf,
            feasible=False
        )

    # ==========================================
    # STEP 8: RECONSTRUCT THE OPTIMAL PARTITION
    # ==========================================

    route_masks = reconstruct_optimal_partition(
        full_mask,
        best_vehicle_count,
        partition_parent
    )

    # ==========================================
    # STEP 9: RECONSTRUCT INDIVIDUAL ROUTES
    # ==========================================

    routes: list[list[int]] = []

    for mask in route_masks:

        route = reconstruct_optimal_route(
            mask,
            route_endpoints,
            parent
        )

        routes.append(route)

    # ==========================================
    # STEP 10: VALIDATE THE COMPLETE SOLUTION
    # ==========================================

    solution = evaluate_solution(
        instance,
        routes
    )

    # A reconstructed optimal solution must
    # satisfy every CVRP constraint.
    if not solution.feasible:

        raise RuntimeError(
            "Exact solver reconstructed "
            "an infeasible solution."
        )

    # Independently verify the reconstructed cost.
    if not math.isclose(
        solution.cost,
        best_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise RuntimeError(
            "Reconstructed solution cost "
            "does not match the DP optimum."
        )

    return solution
