
from src.instance import Instance
from src.solution import Solution
from src.validator import evaluate_solution
from src.fleet_repair import repair_fleet_limit


def initialize_routes(instance: Instance) -> list[list[int]]:

    # Create an empty list to store vehicle routes.
    routes = []

    # Iterate through all customers, excluding the depot.
    for customer in range(1, instance.n + 1):

        # Initially assign each customer to a separate vehicle.
        routes.append([customer])

    # Return the initial singleton routes.
    return routes

def calculate_savings(
    instance: Instance
) -> list[tuple[float, int, int]]:

    # Store the savings value and the corresponding customer pair.
    savings = []

    # Iterate through every customer, excluding the depot.
    for i in range(1, instance.n + 1):

        # Consider each unique customer pair only once.
        for j in range(i + 1, instance.n + 1):

            # Calculate the Clarke-Wright savings value.
            saving = (
                instance.distances[0][i]
                + instance.distances[0][j]
                - instance.distances[i][j]
            )

            # Store the savings value and both customer IDs.
            savings.append((saving, i, j))

    # Return all calculated savings.
    return savings

def sort_savings(
    savings: list[tuple[float, int, int]]
) -> list[tuple[float, int, int]]:

    # Sort customer pairs from the highest
    # savings value to the lowest.
    sorted_savings = sorted(
        savings,
        key=lambda item: item[0],
        reverse=True
    )

    # Return the sorted savings list.
    return sorted_savings

def initialize_route_tracking(
    instance: Instance
) -> tuple[
    dict[int, list[int]],
    dict[int, int],
    dict[int, int]
]:

    # Stores each active route using a unique route ID.
    active_routes = {}

    # Maps every customer to its current route ID.
    customer_to_route = {}

    # Stores the total demand of each active route.
    route_loads = {}

    # Initialize one route for every customer.
    for customer in range(1, instance.n + 1):

        # Initially, the route ID equals the customer ID.
        route_id = customer

        # Create a singleton route.
        active_routes[route_id] = [customer]

        # Associate the customer with its current route.
        customer_to_route[customer] = route_id

        # Store the initial load of the route.
        route_loads[route_id] = instance.demands[customer]

    # Return all three tracking dictionaries.
    return active_routes, customer_to_route, route_loads

def is_endpoint(
    route: list[int],
    customer: int
) -> bool:

    # An empty route has no endpoints.
    if not route:
        return False

    # Check whether the customer is the first
    # or the last customer of the route.
    return (
        customer == route[0]
        or customer == route[-1]
    )

def can_merge(
    instance: Instance,
    i: int,
    j: int,
    active_routes: dict[int, list[int]],
    customer_to_route: dict[int, int],
    route_loads: dict[int, int]
) -> bool:

    # Identify the current routes of both customers.
    route_i = customer_to_route[i]
    route_j = customer_to_route[j]

    # Condition 1:
    # Customers must belong to different routes.
    if route_i == route_j:
        return False

    # Condition 2:
    # Both customers must be route endpoints.
    if not is_endpoint(active_routes[route_i], i):
        return False

    if not is_endpoint(active_routes[route_j], j):
        return False

    # Calculate the combined load of both routes.
    combined_load = (
        route_loads[route_i]
        + route_loads[route_j]
    )

    # Condition 3:
    # The combined load must not exceed capacity.
    if combined_load > instance.capacity:
        return False

    # All merging conditions are satisfied.
    return True

def orient_routes(
    route_i: list[int],
    route_j: list[int],
    i: int,
    j: int
) -> tuple[list[int], list[int]]:

    # Verify that both customers are valid endpoints.
    if not is_endpoint(route_i, i):
        raise ValueError("Customer i is not an endpoint.")

    if not is_endpoint(route_j, j):
        raise ValueError("Customer j is not an endpoint.")

    # Create copies to protect the original routes.
    oriented_i = route_i.copy()
    oriented_j = route_j.copy()

    # Customer i must be the last customer
    # of the first route.
    if oriented_i[-1] != i:
        oriented_i.reverse()

    # Customer j must be the first customer
    # of the second route.
    if oriented_j[0] != j:
        oriented_j.reverse()

    # Return both correctly oriented routes.
    return oriented_i, oriented_j

def merge_routes(
    instance: Instance,
    i: int,
    j: int,
    active_routes: dict[int, list[int]],
    customer_to_route: dict[int, int],
    route_loads: dict[int, int]
) -> bool:

    # Verify that the proposed merge is valid.
    if not can_merge(
        instance,
        i,
        j,
        active_routes,
        customer_to_route,
        route_loads
    ):
        return False

    # Identify the current route IDs.
    route_i = customer_to_route[i]
    route_j = customer_to_route[j]

    # Orient both routes so that i and j
    # will be connected correctly.
    oriented_i, oriented_j = orient_routes(
        active_routes[route_i],
        active_routes[route_j],
        i,
        j
    )

    # Combine both oriented routes.
    merged_route = oriented_i + oriented_j

    # Calculate the combined vehicle load.
    combined_load = (
        route_loads[route_i]
        + route_loads[route_j]
    )

    # Store the merged route using the first route ID.
    active_routes[route_i] = merged_route

    # Update the load of the merged route.
    route_loads[route_i] = combined_load

    # Update the route mapping of customers
    # belonging to the second route.
    for customer in oriented_j:
        customer_to_route[customer] = route_i

    # Remove the obsolete route.
    del active_routes[route_j]

    # Remove the obsolete route load.
    del route_loads[route_j]

    # Indicate that the merge was successful.
    return True

def clarke_wright(instance: Instance) -> Solution:

    # Initialize the three route tracking dictionaries.
    active_routes, customer_to_route, route_loads = (
        initialize_route_tracking(instance)
    )

    # Calculate savings for every unique customer pair.
    savings = calculate_savings(instance)

    # Sort savings from highest to lowest.
    sorted_savings = sort_savings(savings)

    # Process the customer pairs in descending savings order.
    for saving, i, j in sorted_savings:

        # Stop when merges no longer provide positive savings.
        if saving <= 0:
            break

        # Attempt to merge the routes of customers i and j.
        # Invalid merges are automatically rejected.
        merge_routes(
            instance,
            i,
            j,
            active_routes,
            customer_to_route,
            route_loads
        )

    # Convert the remaining active routes into a list.
    final_routes = list(active_routes.values())

    # Independently evaluate cost, loads and feasibility.
    solution = evaluate_solution(
        instance,
        final_routes
    )

    # Return the completed Clarke-Wright solution.
    return solution

def clarke_wright_repaired(
    instance: Instance
) -> Solution:

    # Generate the classical Clarke-Wright solution.
    solution = clarke_wright(instance)

    # Return immediately if the solution is feasible.
    if solution.feasible:
        return solution

    # Attempt to repair fleet-limit violations.
    repaired_solution = repair_fleet_limit(
        instance,
        solution
    )

    # Return the independently evaluated solution.
    return repaired_solution
