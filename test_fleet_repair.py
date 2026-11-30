
from src.parser import parse_instance
from src.clarke_wright import clarke_wright
from src.fleet_repair import (
    calculate_insertion_cost,
    find_best_insertion,
    calculate_removal_savings,
    relocate_customer,
    try_direct_elimination,
    try_preparatory_elimination,
    repair_fleet_limit
)
from src.validator import (
    calculate_route_cost,
    evaluate_solution
)
from math import isclose

# Load the benchmark that exceeds its vehicle limit.
instance = parse_instance(
    "data/benchmarks/A-n45-k6.vrp"
)

# Generate the original Clarke-Wright solution.
solution = clarke_wright(instance)

print("Instance:", instance.name)
print("Vehicle limit:", instance.vehicle_limit)
print("Vehicles used:", len(solution.routes))
print("Feasible:", solution.feasible)

# Examine every route and its individual customers.
for index, route in enumerate(solution.routes):

    load = solution.route_loads[index]

    # Calculate the remaining capacity.
    remaining_capacity = instance.capacity - load

    print("=" * 50)
    print("Route:", index + 1)
    print("Customers:", route)
    print("Total load:", load)
    print("Remaining capacity:", remaining_capacity)

    # Display the demand of each individual customer.
    for customer in route:

        print(
            "Customer:", customer,
            "| Demand:", instance.demands[customer]
        )

# ==========================================
# INSERTION COST TESTS
# ==========================================

# Use an existing route from A-n45-k6.
test_route = [6, 24, 37, 27, 43]

# Select a customer from another route.
customer = 32

# Independently calculate the original route cost.
original_cost = calculate_route_cost(
    instance,
    test_route
)

print("=" * 50)
print("INSERTION COST TESTS")

# Test every possible insertion position.
for position in range(len(test_route) + 1):

    # Calculate the predicted additional cost.
    predicted_cost = calculate_insertion_cost(
        instance,
        test_route,
        customer,
        position
    )

    # Create a copy of the original route.
    new_route = test_route.copy()

    # Insert the customer at the selected position.
    new_route.insert(position, customer)

    # Independently calculate the new route cost.
    new_cost = calculate_route_cost(
        instance,
        new_route
    )

    # Calculate the actual cost difference.
    actual_cost = new_cost - original_cost

    # Verify that both calculations agree.
    assert isclose(
        predicted_cost,
        actual_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    print(
        "Position:", position,
        "| Predicted cost:", predicted_cost,
        "| Actual cost:", actual_cost
    )

# Verify that the original route was not modified.
assert test_route == [6, 24, 37, 27, 43]

# Test insertion into an empty route.
empty_insertion_cost = calculate_insertion_cost(
    instance,
    [],
    customer,
    0
)

assert isclose(
    empty_insertion_cost,
    calculate_route_cost(instance, [customer])
)

print("Empty route insertion test passed.")
print("All insertion cost tests passed.")


# ==========================================
# BEST INSERTION POSITION TESTS
# ==========================================

print("=" * 50)
print("BEST INSERTION POSITION TESTS")


# Test 1: Find the best insertion position
# for customer 32 in Route 4.
test_route = [6, 24, 37, 27, 43]

best_position, best_cost = find_best_insertion(
    instance,
    test_route,
    32
)

print("Original route:", test_route)
print("Customer to insert:", 32)
print("Best insertion position:", best_position)
print("Best insertion cost:", best_cost)

# Verify the results obtained in the previous tests.
assert best_position == 5
assert best_cost == 18.0

print("Best insertion identification test passed.")


# Test 2: Independently verify the insertion cost.
new_route = test_route.copy()

new_route.insert(best_position, 32)

original_cost = calculate_route_cost(
    instance,
    test_route
)

new_cost = calculate_route_cost(
    instance,
    new_route
)

assert isclose(
    new_cost - original_cost,
    best_cost
)

print("Updated route:", new_route)
print("Independent insertion cost test passed.")


# Test 3: Verify that no other position is cheaper.
for position in range(len(test_route) + 1):

    candidate_cost = calculate_insertion_cost(
        instance,
        test_route,
        32,
        position
    )

    assert best_cost <= candidate_cost

print("Minimum insertion cost test passed.")


# Test 4: Verify that the original route is unchanged.
assert test_route == [6, 24, 37, 27, 43]

print("Original route protection test passed.")


# Test 5: Find the best insertion into an empty route.
empty_position, empty_cost = find_best_insertion(
    instance,
    [],
    32
)

assert empty_position == 0

assert isclose(
    empty_cost,
    calculate_route_cost(instance, [32])
)

print("Empty route best insertion test passed.")


# Test 6: Verify deterministic handling of equal costs.
# With symmetric distances, inserting before or after
# a singleton customer produces the same cost.
tie_position, tie_cost = find_best_insertion(
    instance,
    [6],
    32
)

assert isclose(
    calculate_insertion_cost(instance, [6], 32, 0),
    calculate_insertion_cost(instance, [6], 32, 1)
)

assert tie_position == 0

print("Equal-cost tie handling test passed.")

print("All best insertion tests passed.")

# ==========================================
# CUSTOMER REMOVAL SAVINGS TESTS
# ==========================================

print("=" * 50)
print("CUSTOMER REMOVAL SAVINGS TESTS")


# Test 1: Examine every removal position
# in the original Route 7.
test_route = [26, 29, 32, 13, 7, 28]

original_cost = calculate_route_cost(
    instance,
    test_route
)

for position in range(len(test_route)):

    # Identify the customer being removed.
    customer = test_route[position]

    # Calculate the predicted removal savings.
    predicted_savings = calculate_removal_savings(
        instance,
        test_route,
        position
    )

    # Create a copy of the original route.
    new_route = test_route.copy()

    # Remove the selected customer.
    new_route.pop(position)

    # Independently calculate the new route cost.
    new_cost = calculate_route_cost(
        instance,
        new_route
    )

    # Calculate the actual transportation savings.
    actual_savings = original_cost - new_cost

    # Verify that both calculations agree.
    assert isclose(
        predicted_savings,
        actual_savings,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    print(
        "Customer:", customer,
        "| Position:", position,
        "| Predicted savings:", predicted_savings,
        "| Actual savings:", actual_savings
    )

print("All removal position tests passed.")


# Test 2: Verify original route protection.
assert test_route == [26, 29, 32, 13, 7, 28]

print("Original route protection test passed.")


# Test 3: Remove the only customer
# from a singleton route.
singleton_savings = calculate_removal_savings(
    instance,
    [1],
    0
)

assert isclose(
    singleton_savings,
    calculate_route_cost(instance, [1])
)

print("Singleton removal savings:", singleton_savings)
print("Singleton removal test passed.")


# Test 4: Reject invalid removal positions.
for invalid_position in [-1, len(test_route)]:

    try:
        calculate_removal_savings(
            instance,
            test_route,
            invalid_position
        )

    except ValueError:
        print(
            "Invalid position rejected:",
            invalid_position
        )

    else:
        raise AssertionError(
            "Invalid removal position was accepted."
        )


# Test 5: Reject removal from an empty route.
try:
    calculate_removal_savings(
        instance,
        [],
        0
    )

except ValueError:
    print("Empty route removal rejection passed.")

else:
    raise AssertionError(
        "Removal from an empty route was accepted."
    )


print("All customer removal savings tests passed.")

# ==========================================
# CUSTOMER RELOCATION TESTS
# ==========================================

print("=" * 50)
print("CUSTOMER RELOCATION TESTS")


# Create independent copies of the original solution.
repair_routes = [
    route.copy()
    for route in solution.routes
]

repair_loads = solution.route_loads.copy()


# Test 1: Reject relocation within the same route.
assert relocate_customer(
    instance,
    repair_routes,
    repair_loads,
    6,
    6,
    2
) is False

print("Same-route relocation rejection passed.")


# Test 2: Reject relocation that exceeds capacity.
# Customer 1 has demand 19.
# Route 7 has only 11 units of free capacity.
assert relocate_customer(
    instance,
    repair_routes,
    repair_loads,
    0,
    6,
    0
) is False

print("Capacity violation rejection passed.")


# Verify that the rejected moves changed nothing.
assert repair_routes == solution.routes
assert repair_loads == solution.route_loads

print("Rejected relocation protection test passed.")


# Test 3: Move customer 32 from Route 7 to Route 4.
# Route 7 has index 6.
# Route 4 has index 3.
# Customer 32 has position 2 in Route 7.
success = relocate_customer(
    instance,
    repair_routes,
    repair_loads,
    6,
    3,
    2
)

assert success is True

print("First customer relocation passed.")


# Test 4: Verify the updated route structures.
assert repair_routes[6] == [
    26, 29, 13, 7, 28
]

assert repair_routes[3] == [
    6, 24, 37, 27, 43, 32
]

print("Updated Route 7:", repair_routes[6])
print("Updated Route 4:", repair_routes[3])

print("Route structure test passed.")


# Test 5: Verify the updated vehicle loads.
assert repair_loads[6] == 81
assert repair_loads[3] == 99

print("Updated Route 7 load:", repair_loads[6])
print("Updated Route 4 load:", repair_loads[3])

print("Route load update test passed.")


# Test 6: Independently verify the relocation cost.
checked_solution = evaluate_solution(
    instance,
    repair_routes
)

assert checked_solution.cost == 1010.0
assert checked_solution.route_loads == repair_loads

print("Cost after first relocation:", checked_solution.cost)

print("Independent relocation cost test passed.")


# Test 7: Move customer 1 from Route 1 to Route 7.
success = relocate_customer(
    instance,
    repair_routes,
    repair_loads,
    0,
    6,
    0
)

assert success is True

print("Second customer relocation passed.")


# Test 8: Verify that Route 1 is now empty.
assert repair_routes[0] == []
assert repair_loads[0] == 0

# Route 7 must now be fully loaded.
assert repair_loads[6] == 100

print("Route 1:", repair_routes[0])
print("Route 7:", repair_routes[6])
print("Route 7 load:", repair_loads[6])

print("Route elimination test passed.")


# Test 9: Remove empty routes.
final_routes = [
    route
    for route in repair_routes
    if route
]

assert len(final_routes) == 6

print("Remaining vehicles:", len(final_routes))


# Test 10: Independently validate the repaired solution.
repaired_solution = evaluate_solution(
    instance,
    final_routes
)

assert repaired_solution.feasible is True

assert sum(repaired_solution.route_loads) == 593

print("Repaired solution cost:", repaired_solution.cost)
print("Repaired solution feasible:", repaired_solution.feasible)

print("Independent feasibility test passed.")


# Test 11: Verify original solution protection.
assert len(solution.routes) == 7
assert solution.cost == 997.0
assert solution.feasible is False

assert solution.routes[0] == [1]

print("Original solution protection test passed.")


print("All customer relocation tests passed.")

# ==========================================
# DIRECT ROUTE ELIMINATION TESTS
# ==========================================

print("=" * 50)
print("DIRECT ROUTE ELIMINATION TESTS")


# Test 1: Create a fresh copy of the original
# infeasible Clarke-Wright solution.
direct_routes = [
    route.copy()
    for route in solution.routes
]

direct_loads = solution.route_loads.copy()


# Attempt to eliminate Route 1 directly.
success = try_direct_elimination(
    instance,
    direct_routes,
    direct_loads,
    0
)

# Direct elimination should fail because no other
# vehicle has sufficient capacity for customer 1.
assert success is False

print("Impossible direct elimination rejection passed.")


# Test 2: Verify that the unsuccessful attempt
# did not modify the original routes or loads.
assert direct_routes == solution.routes
assert direct_loads == solution.route_loads

print("Failed elimination protection test passed.")


# Test 3: Create sufficient capacity by relocating
# customer 32 from Route 7 to Route 4.
success = relocate_customer(
    instance,
    direct_routes,
    direct_loads,
    6,
    3,
    2
)

assert success is True

assert direct_loads[6] == 81
assert direct_loads[3] == 99

print("Preparatory relocation test passed.")


# Test 4: Automatically eliminate Route 1.
success = try_direct_elimination(
    instance,
    direct_routes,
    direct_loads,
    0
)

assert success is True

assert direct_routes[0] == []
assert direct_loads[0] == 0

print("Automatic direct elimination test passed.")


# Test 5: Verify the selected destination.
assert 1 in direct_routes[6]
assert direct_loads[6] == 100

print("Automatic destination selection test passed.")


# Test 6: Remove empty routes and validate.
final_direct_routes = [
    route
    for route in direct_routes
    if route
]

direct_solution = evaluate_solution(
    instance,
    final_direct_routes
)

assert len(direct_solution.routes) == 6
assert direct_solution.feasible is True

assert direct_solution.cost == 989.0

assert sum(direct_solution.route_loads) == 593

print("Vehicles used:", len(direct_solution.routes))
print("Final cost:", direct_solution.cost)
print("Feasible:", direct_solution.feasible)

print("Independent validation test passed.")


# Test 7: Reject an already empty route.
assert try_direct_elimination(
    instance,
    direct_routes,
    direct_loads,
    0
) is False

print("Empty source route rejection passed.")


# Test 8: Verify original solution protection.
assert solution.routes[0] == [1]
assert solution.cost == 997.0
assert solution.feasible is False

print("Original solution protection test passed.")

print("All direct route elimination tests passed.")

# ==========================================
# AUTOMATIC PREPARATORY ELIMINATION TESTS
# ==========================================

print("=" * 50)
print("AUTOMATIC PREPARATORY ELIMINATION TESTS")


# Create fresh copies of the original
# infeasible Clarke-Wright solution.
auto_routes = [
    route.copy()
    for route in solution.routes
]

auto_loads = solution.route_loads.copy()


# Test 1: Reject an invalid source index.
assert try_preparatory_elimination(
    instance,
    auto_routes,
    auto_loads,
    -1
) is False

print("Invalid source index rejection passed.")


# Test 2: Reject a non-singleton source route.
assert try_preparatory_elimination(
    instance,
    auto_routes,
    auto_loads,
    1
) is False

print("Non-singleton source rejection passed.")


# Verify that rejected attempts changed nothing.
assert auto_routes == solution.routes
assert auto_loads == solution.route_loads

print("Rejected repair protection test passed.")


# Test 3: Automatically discover a repair
# that eliminates the singleton Route 1.
success = try_preparatory_elimination(
    instance,
    auto_routes,
    auto_loads,
    0
)

assert success is True

print("Automatic preparatory elimination passed.")


# Test 4: Verify that the source route is empty.
assert auto_routes[0] == []
assert auto_loads[0] == 0

print("Source route elimination passed.")


# Test 5: Verify vehicle capacity constraints.
assert all(
    load <= instance.capacity
    for load in auto_loads
)

print("Capacity preservation test passed.")


# Test 6: Remove empty routes.
final_auto_routes = [
    route
    for route in auto_routes
    if route
]

assert len(final_auto_routes) == 6

print("Vehicle limit test passed.")


# Test 7: Independently evaluate the repaired solution.
auto_solution = evaluate_solution(
    instance,
    final_auto_routes
)

assert auto_solution.feasible is True

print("Independent feasibility test passed.")


# Test 8: Verify customer demand preservation.
assert sum(auto_solution.route_loads) == 593

print("Demand preservation test passed.")


# Test 9: Verify that the automatic search
# is at least as good as our manual repair.
assert auto_solution.cost <= 989.0

print("Automatic repair cost test passed.")


# Test 10: Verify original solution protection.
assert solution.routes[0] == [1]
assert len(solution.routes) == 7
assert solution.cost == 997.0
assert solution.feasible is False

print("Original solution protection test passed.")


# Display the automatically repaired solution.
print("=" * 50)
print("AUTOMATIC FLEET REPAIR RESULTS")

print("Instance:", instance.name)
print("Original vehicles:", len(solution.routes))
print("Repaired vehicles:", len(auto_solution.routes))
print("Original cost:", solution.cost)
print("Manual repair cost:", 989.0)
print("Automatic repair cost:", auto_solution.cost)
print("Feasible:", auto_solution.feasible)


# Display the final routes and their loads.
for index, route in enumerate(auto_solution.routes):

    print(
        "Route", index + 1,
        ":", route,
        "| Load:", auto_solution.route_loads[index]
    )


# Calculate the gap from the best-known solution.
if instance.bks is not None:

    gap = (
        (auto_solution.cost - instance.bks)
        / instance.bks
    ) * 100

    print("BKS gap (%):", round(gap, 2))


print("=" * 50)
print("All automatic preparatory elimination tests passed.")

# ==========================================
# COMPLETE FLEET REPAIR TESTS
# ==========================================

print("=" * 50)
print("COMPLETE FLEET REPAIR TESTS")


# Test 1: Automatically repair the original
# infeasible Clarke-Wright solution.
final_repaired_solution = repair_fleet_limit(
    instance,
    solution
)

assert final_repaired_solution.feasible is True

print("Complete automatic repair test passed.")


# Test 2: Verify the vehicle limit.
assert len(final_repaired_solution.routes) == 6

print("Vehicle limit verification passed.")



# Test 3: Examine the actual transportation cost.
print("Actual repaired cost:", final_repaired_solution.cost)

print("Repaired routes:")

# Display every repaired route and its load.
for index, route in enumerate(final_repaired_solution.routes):

    print(
        "Route", index + 1,
        ":", route,
        "| Load:", final_repaired_solution.route_loads[index]
    )


# Test 4: Verify capacity constraints.
assert all(
    load <= instance.capacity
    for load in final_repaired_solution.route_loads
)

print("Capacity verification passed.")


# Test 5: Verify total demand preservation.
assert sum(
    final_repaired_solution.route_loads
) == sum(instance.demands)

print("Demand preservation test passed.")


# Test 6: Independently validate the final result.
independent_solution = evaluate_solution(
    instance,
    final_repaired_solution.routes
)

assert independent_solution.feasible is True

assert (
    independent_solution.cost
    == final_repaired_solution.cost
)

assert (
    independent_solution.route_loads
    == final_repaired_solution.route_loads
)

print("Independent validation test passed.")


# Test 7: Verify original solution protection.
assert solution.cost == 997.0
assert len(solution.routes) == 7
assert solution.feasible is False
assert solution.routes[0] == [1]

print("Original solution protection passed.")


# Test 8: Verify that an already feasible
# solution remains unchanged.
feasible_instance = parse_instance(
    "data/benchmarks/A-n32-k5.vrp"
)

feasible_solution = clarke_wright(
    feasible_instance
)

unchanged_solution = repair_fleet_limit(
    feasible_instance,
    feasible_solution
)

assert unchanged_solution.feasible is True
assert unchanged_solution.cost == feasible_solution.cost

assert (
    unchanged_solution.routes
    == feasible_solution.routes
)

assert (
    unchanged_solution.route_loads
    == feasible_solution.route_loads
)

print("Already feasible solution protection passed.")


# Test 9: Reject a solution with missing customers.
invalid_solution = evaluate_solution(
    instance,
    [[1]]
)

rejected_solution = repair_fleet_limit(
    instance,
    invalid_solution
)

assert rejected_solution.feasible is False
assert rejected_solution.routes == [[1]]

print("Missing customer rejection passed.")


# Test 10: Verify deterministic behavior.
second_repaired_solution = repair_fleet_limit(
    instance,
    solution
)

assert (
    second_repaired_solution.routes
    == final_repaired_solution.routes
)

assert (
    second_repaired_solution.cost
    == final_repaired_solution.cost
)

print("Deterministic repair test passed.")


# Display the final repair results.
print("=" * 50)
print("FINAL FLEET REPAIR RESULTS")

print("Instance:", instance.name)
print("Original cost:", solution.cost)
print("Repaired cost:", final_repaired_solution.cost)

print(
    "Original vehicles:",
    len(solution.routes)
)

print(
    "Repaired vehicles:",
    len(final_repaired_solution.routes)
)

print(
    "Feasible:",
    final_repaired_solution.feasible
)

print("=" * 50)
print("All complete fleet repair tests passed.")
