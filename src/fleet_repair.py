
from src.instance import Instance
from src.solution import Solution
from src.validator import evaluate_solution

def calculate_insertion_cost(
    instance: Instance,
    route: list[int],
    customer: int,
    position: int
) -> float:

    # Verify that the insertion position is valid.
    if position < 0 or position > len(route):
        raise ValueError("Invalid insertion position.")

    # Identify the customer before the insertion position.
    # Use the depot if inserting at the beginning.
    if position == 0:
        previous = 0
    else:
        previous = route[position - 1]

    # Identify the customer after the insertion position.
    # Use the depot if inserting at the end.
    if position == len(route):
        following = 0
    else:
        following = route[position]

    # Calculate the change in transportation cost.
    insertion_cost = (
        instance.distances[previous][customer]
        + instance.distances[customer][following]
        - instance.distances[previous][following]
    )

    return insertion_cost

def find_best_insertion(
    instance: Instance,
    route: list[int],
    customer: int
) -> tuple[int, float]:

    # Initialize the best insertion position.
    best_position = 0

    # Initialize the best cost to positive infinity.
    best_cost = float("inf")

    # Examine every possible insertion position.
    for position in range(len(route) + 1):

        # Calculate the additional transportation cost.
        cost = calculate_insertion_cost(
            instance,
            route,
            customer,
            position
        )

        # Update the best result if a cheaper
        # insertion position is found.
        if cost < best_cost:

            best_cost = cost
            best_position = position

    # Return the cheapest position and its cost.
    return best_position, best_cost

def calculate_removal_savings(
    instance: Instance,
    route: list[int],
    position: int
) -> float:

    # Verify that the removal position is valid.
    if position < 0 or position >= len(route):
        raise ValueError("Invalid removal position.")

    # Identify the customer to be removed.
    customer = route[position]

    # Identify the preceding customer.
    # Use the depot if removing the first customer.
    if position == 0:
        previous = 0
    else:
        previous = route[position - 1]

    # Identify the following customer.
    # Use the depot if removing the last customer.
    if position == len(route) - 1:
        following = 0
    else:
        following = route[position + 1]

    # Calculate the transportation cost saved
    # by removing the selected customer.
    removal_savings = (
        instance.distances[previous][customer]
        + instance.distances[customer][following]
        - instance.distances[previous][following]
    )

    return removal_savings

def relocate_customer(
    instance: Instance,
    routes: list[list[int]],
    route_loads: list[int],
    source_index: int,
    destination_index: int,
    customer_position: int
) -> bool:

    # Reject relocation within the same route.
    if source_index == destination_index:
        return False

    # Identify the source and destination routes.
    source_route = routes[source_index]
    destination_route = routes[destination_index]

    # Verify that the customer position is valid.
    if (
        customer_position < 0
        or customer_position >= len(source_route)
    ):
        return False

    # Identify the customer and its demand.
    customer = source_route[customer_position]
    demand = instance.demands[customer]

    # Verify that the destination route has
    # sufficient remaining capacity.
    if (
        route_loads[destination_index] + demand
        > instance.capacity
    ):
        return False

    # Find the cheapest insertion position
    # in the destination route.
    best_position, best_cost = find_best_insertion(
        instance,
        destination_route,
        customer
    )

    # Remove the customer from the source route.
    source_route.pop(customer_position)

    # Insert the customer into the destination route.
    destination_route.insert(
        best_position,
        customer
    )

    # Update both route loads.
    route_loads[source_index] -= demand
    route_loads[destination_index] += demand

    # Indicate successful relocation.
    return True

def try_direct_elimination(
    instance: Instance,
    routes: list[list[int]],
    route_loads: list[int],
    source_index: int
) -> bool:

    # Reject an invalid source route index.
    if source_index < 0 or source_index >= len(routes):
        return False

    # An empty route does not require elimination.
    if not routes[source_index]:
        return False

    # Create temporary copies so that unsuccessful
    # elimination attempts cannot damage the solution.
    trial_routes = [
        route.copy()
        for route in routes
    ]

    trial_loads = route_loads.copy()

    # Continue until the selected route becomes empty.
    while trial_routes[source_index]:

        # Select the customer with the largest demand.
        customer_position = max(
            range(len(trial_routes[source_index])),
            key=lambda position: instance.demands[
                trial_routes[source_index][position]
            ]
        )

        customer = trial_routes[source_index][customer_position]

        demand = instance.demands[customer]

        # Initialize the best destination.
        best_destination = None
        best_cost = float("inf")

        # Examine every possible destination route.
        for destination_index, destination_route in enumerate(
            trial_routes
        ):

            # Do not insert into the source route.
            if destination_index == source_index:
                continue

            # Do not reactivate previously eliminated routes.
            if not destination_route:
                continue

            # Reject destinations with insufficient capacity.
            if (
                trial_loads[destination_index] + demand
                > instance.capacity
            ):
                continue

            # Find the cheapest insertion position.
            _, insertion_cost = find_best_insertion(
                instance,
                destination_route,
                customer
            )

            # Keep the cheapest feasible destination.
            if insertion_cost < best_cost:

                best_cost = insertion_cost
                best_destination = destination_index

        # If no destination is available, abandon
        # the attempt without modifying the original solution.
        if best_destination is None:
            return False

        # Relocate the customer into the best destination.
        success = relocate_customer(
            instance,
            trial_routes,
            trial_loads,
            source_index,
            best_destination,
            customer_position
        )

        if not success:
            return False

    # Apply the successful elimination to the original lists.
    routes[:] = trial_routes
    route_loads[:] = trial_loads

    return True

def try_preparatory_elimination(
    instance: Instance,
    routes: list[list[int]],
    route_loads: list[int],
    source_index: int
) -> bool:

    # Reject an invalid source route index.
    if source_index < 0 or source_index >= len(routes):
        return False

    # This repair mechanism currently supports
    # eliminating singleton source routes.
    if len(routes[source_index]) != 1:
        return False

    # Identify the customer we want to relocate.
    customer_x = routes[source_index][0]
    demand_x = instance.demands[customer_x]

    # Calculate the savings from eliminating
    # the singleton source route.
    removal_x = calculate_removal_savings(
        instance,
        routes[source_index],
        0
    )

    # Store the cheapest feasible relocation sequence.
    best_candidate: tuple[int, int, int] | None = None
    best_total_cost = float("inf")

    # Examine every possible intermediate route.
    for intermediate_index, intermediate_route in enumerate(
        routes
    ):

        # Skip the source route and empty routes.
        if intermediate_index == source_index:
            continue

        if not intermediate_route:
            continue

        # Examine every customer in the intermediate route.
        for position_y, customer_y in enumerate(
            intermediate_route
        ):

            demand_y = instance.demands[customer_y]

            # Check whether removing customer y creates
            # sufficient capacity for customer x.
            if (
                route_loads[intermediate_index]
                - demand_y
                + demand_x
                > instance.capacity
            ):
                continue

            # Calculate the savings from removing y.
            removal_y = calculate_removal_savings(
                instance,
                intermediate_route,
                position_y
            )

            # Create the intermediate route after removing y.
            temporary_route = intermediate_route.copy()
            temporary_route.pop(position_y)

            # Find the cheapest insertion of customer x
            # into the modified intermediate route.
            _, insertion_x = find_best_insertion(
                instance,
                temporary_route,
                customer_x
            )

            # Examine every possible destination route.
            for destination_index, destination_route in enumerate(
                routes
            ):

                # All three routes must be different.
                if destination_index == source_index:
                    continue

                if destination_index == intermediate_index:
                    continue

                # Do not reactivate empty routes.
                if not destination_route:
                    continue

                # Check whether the destination can receive y.
                if (
                    route_loads[destination_index]
                    + demand_y
                    > instance.capacity
                ):
                    continue

                # Find the cheapest insertion of y.
                _, insertion_y = find_best_insertion(
                    instance,
                    destination_route,
                    customer_y
                )

                # Calculate the total cost change
                # produced by both relocations.
                total_cost = (
                    insertion_y - removal_y
                    + insertion_x - removal_x
                )

                # Save the cheapest feasible candidate.
                if total_cost < best_total_cost:

                    best_total_cost = total_cost

                    best_candidate = (
                        intermediate_index,
                        destination_index,
                        position_y
                    )

    # No feasible relocation sequence was found.
    if best_candidate is None:
        return False

    # Extract the selected relocation information.
    intermediate_index, destination_index, position_y = (
        best_candidate
    )

    # Create temporary copies to protect the original solution.
    trial_routes = [
        route.copy()
        for route in routes
    ]

    trial_loads = route_loads.copy()

    # First relocation:
    # Move customer y from the intermediate route
    # to the destination route.
    success = relocate_customer(
        instance,
        trial_routes,
        trial_loads,
        intermediate_index,
        destination_index,
        position_y
    )

    if not success:
        return False

    # Second relocation:
    # Move customer x from the source route
    # to the intermediate route.
    success = relocate_customer(
        instance,
        trial_routes,
        trial_loads,
        source_index,
        intermediate_index,
        0
    )

    if not success:
        return False

    # Verify that the source route was eliminated.
    if trial_routes[source_index]:
        return False

    # Apply the successful repair.
    routes[:] = trial_routes
    route_loads[:] = trial_loads

    return True

def repair_fleet_limit(
    instance: Instance,
    solution: Solution
) -> Solution:

    # Independently evaluate the supplied routes.
    checked_solution = evaluate_solution(
        instance,
        solution.routes
    )

    # If the solution is already feasible,
    # no repair is required.
    if checked_solution.feasible:
        return checked_solution

    # Verify that every customer is present exactly once.
    all_customers = [
        customer
        for route in checked_solution.routes
        for customer in route
    ]

    if len(all_customers) != instance.n:
        return checked_solution

    if any(
        type(customer) is not int
        for customer in all_customers
    ):
        return checked_solution

    if set(all_customers) != set(
        range(1, instance.n + 1)
    ):
        return checked_solution

    # This repair function handles fleet-limit
    # violations, not overloaded routes.
    if any(
        load > instance.capacity
        for load in checked_solution.route_loads
    ):
        return checked_solution

    # Create independent working copies.
    # Remove any existing empty routes.
    routes = [
        route.copy()
        for route in checked_solution.routes
        if route
    ]

    route_loads = [
        sum(instance.demands[c] for c in route)
        for route in routes
    ]

    # Continue while too many vehicles are used.
    while len(routes) > instance.vehicle_limit:

        # Sort candidate routes by increasing load.
        candidate_indices = sorted(
            range(len(routes)),
            key=lambda index: route_loads[index]
        )

        # Track whether an elimination succeeds.
        eliminated = False

        # First attempt direct route elimination.
        for source_index in candidate_indices:

            if try_direct_elimination(
                instance,
                routes,
                route_loads,
                source_index
            ):

                eliminated = True
                break

        # If direct elimination fails for every route,
        # attempt preparatory elimination.
        if not eliminated:

            for source_index in candidate_indices:

                if try_preparatory_elimination(
                    instance,
                    routes,
                    route_loads,
                    source_index
                ):

                    eliminated = True
                    break

        # Stop if neither strategy can eliminate a route.
        if not eliminated:
            break

        # Remove empty routes and their corresponding loads.
        remaining_routes = [
            (route, load)
            for route, load in zip(routes, route_loads)
            if route
        ]

        routes = [
            route
            for route, load in remaining_routes
        ]

        route_loads = [
            load
            for route, load in remaining_routes
        ]

    # Independently evaluate the final repaired solution.
    return evaluate_solution(instance, routes)
