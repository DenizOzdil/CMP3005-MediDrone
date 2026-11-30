
from src.instance import Instance
from src.solution import Solution


def calculate_route_load(
    instance: Instance,
    route: list[int]
) -> int:

    # Initialize the total demand of the route.
    total_load = 0

    # Visit every customer included in the route.
    for customer in route:

        # Add the customer's demand to the total load.
        total_load += instance.demands[customer]

    # Return the total demand carried by the vehicle.
    return total_load


def calculate_route_cost(
    instance: Instance,
    route: list[int]
) -> float:

    # An empty route has no transportation cost.
    if not route:
        return 0.0

    # Calculate the distance from the depot to the first customer.
    total_cost = instance.distances[0][route[0]]

    # Calculate distances between consecutive customers.
    for i in range(len(route) - 1):

        # Identify the current and next customers.
        current_customer = route[i]
        next_customer = route[i + 1]

        # Add the distance between the two customers.
        total_cost += instance.distances[
            current_customer
        ][next_customer]

    # Add the distance from the last customer back to the depot.
    total_cost += instance.distances[route[-1]][0]

    # Return the complete route cost.
    return total_cost

def calculate_total_cost(
    instance: Instance,
    routes: list[list[int]]
) -> float:

    # Initialize the total transportation cost.
    total_cost = 0.0

    # Iterate through every vehicle route.
    for route in routes:

        # Calculate and add the cost of the current route.
        total_cost += calculate_route_cost(instance, route)

    # Return the combined cost of all vehicle routes.
    return total_cost



def is_feasible(
    instance: Instance,
    routes: list[list[int]]
) -> bool:

    # Count only vehicles that actually serve customers.
    used_vehicles = sum(1 for route in routes if route)

    # Reject solutions exceeding the available vehicle limit.
    if used_vehicles > instance.vehicle_limit:
        return False

    # Store the IDs of previously visited customers.
    visited = set()

    # Iterate through every vehicle route.
    for route in routes:

        # Iterate through every customer in the route.
        for customer in route:

            # Ensure that the customer ID is an integer.
            if type(customer) is not int:
                return False

            # Reject depot IDs and out-of-range customer IDs.
            if customer < 1 or customer > instance.n:
                return False

            # Reject customers that have already been visited.
            if customer in visited:
                return False

            # Mark the customer as visited.
            visited.add(customer)

        # Calculate the total demand assigned to this vehicle.
        route_load = calculate_route_load(instance, route)

        # Reject routes exceeding the vehicle capacity.
        if route_load > instance.capacity:
            return False

    # Ensure that every customer has been visited.
    if len(visited) != instance.n:
        return False

    # All CVRP feasibility constraints have passed.
    return True

def evaluate_solution(
    instance: Instance,
    routes: list[list[int]]
) -> Solution:

    # Create independent copies of the candidate routes.
    copied_routes = [
        route.copy() for route in routes
    ]

    # Independently verify all CVRP constraints.
    feasible = is_feasible(instance, copied_routes)

    # Ensure that customer IDs are safe for list indexing.
    for route in copied_routes:
        for customer in route:

            if type(customer) is not int:
                return Solution(
                    routes=copied_routes,
                    route_loads=[],
                    cost=float("inf"),
                    feasible=False
                )

            if customer < 1 or customer > instance.n:
                return Solution(
                    routes=copied_routes,
                    route_loads=[],
                    cost=float("inf"),
                    feasible=False
                )

    # Calculate the load of every vehicle.
    route_loads = [
        calculate_route_load(instance, route)
        for route in copied_routes
    ]

    # Independently calculate the total transportation cost.
    cost = calculate_total_cost(
        instance,
        copied_routes
    )

    # Construct and return the evaluated Solution object.
    return Solution(
        routes=copied_routes,
        route_loads=route_loads,
        cost=cost,
        feasible=feasible
    )
