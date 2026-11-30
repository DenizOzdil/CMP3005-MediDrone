
from src.parser import parse_instance
from src.clarke_wright import (
    initialize_routes,
    calculate_savings,
    sort_savings,
    initialize_route_tracking,
    is_endpoint,
    can_merge,
    orient_routes,
    merge_routes,
    clarke_wright
)
from src.validator import evaluate_solution


# Load the first benchmark instance.
instance = parse_instance(
    "data/benchmarks/A-n32-k5.vrp"
)


# ==========================================
# ROUTE INITIALIZATION TESTS
# ==========================================

# Initialize one route per customer.
routes = initialize_routes(instance)

# Independently evaluate the initial routes.
solution = evaluate_solution(instance, routes)

# Display the initial solution information.
print("Instance:", instance.name)
print("Initial routes:", routes)
print("Number of customers:", instance.n)
print("Number of routes:", len(routes))
print("Vehicle limit:", instance.vehicle_limit)
print("Initial cost:", solution.cost)
print("Initial solution feasible:", solution.feasible)

# Verify that every customer has a separate route.
assert len(routes) == instance.n

# Verify that every route contains exactly one customer.
assert all(len(route) == 1 for route in routes)

# Verify that all customers are included in order.
assert routes == [
    [customer]
    for customer in range(1, instance.n + 1)
]

# Verify the initial transportation cost.
assert solution.cost == 3744.0

# The initial solution exceeds the vehicle limit.
assert solution.feasible is False

print("Route initialization tests passed.")


# ==========================================
# PAIRWISE SAVINGS CALCULATION TESTS
# ==========================================

# Calculate savings for every customer pair.
savings = calculate_savings(instance)

# Calculate the expected number of unique pairs.
expected_pairs = instance.n * (instance.n - 1) // 2

# Display the savings information.
print("Number of savings pairs:", len(savings))
print("Expected savings pairs:", expected_pairs)
print("First five savings:", savings[:5])

# Verify that all unique pairs were calculated.
assert len(savings) == expected_pairs

# Verify the savings between customers 1 and 2.
assert savings[0] == (53.0, 1, 2)

# Verify that all customer pairs are valid.
assert all(
    1 <= i < j <= instance.n
    for saving, i, j in savings
)

# Verify that no customer pair appears twice.
unique_pairs = {
    (i, j)
    for saving, i, j in savings
}

assert len(unique_pairs) == expected_pairs

print("Savings calculation tests passed.")


# ==========================================
# SAVINGS SORTING TESTS
# ==========================================

# Keep a copy of the original savings list.
original_savings = savings.copy()

# Sort all savings in descending order.
sorted_savings = sort_savings(savings)

# Display the highest and lowest savings.
print("Top 10 savings:", sorted_savings[:10])
print("Lowest saving:", sorted_savings[-1])

# Verify that no savings entries were lost.
assert len(sorted_savings) == len(savings)

# Verify that every entry is preserved.
assert set(sorted_savings) == set(savings)

# Verify that savings are in descending order.
for i in range(len(sorted_savings) - 1):

    assert (
        sorted_savings[i][0]
        >= sorted_savings[i + 1][0]
    )

# Verify that the original list remains unchanged.
assert savings == original_savings

print("Savings sorting tests passed.")

# ==========================================
# ROUTE MEMBERSHIP TRACKING TESTS
# ==========================================

# Initialize the route tracking dictionaries.
active_routes, customer_to_route, route_loads = (
    initialize_route_tracking(instance)
)

# Display the tracking information.
print("Number of active routes:", len(active_routes))
print("Number of tracked customers:", len(customer_to_route))
print("Number of tracked loads:", len(route_loads))

# Examine the customers with the highest saving.
print("Route 4:", active_routes[4])
print("Route 11:", active_routes[11])

print("Customer 4 route ID:", customer_to_route[4])
print("Customer 11 route ID:", customer_to_route[11])

print("Route 4 load:", route_loads[4])
print("Route 11 load:", route_loads[11])

# Verify that every customer has an active route.
assert len(active_routes) == instance.n

# Verify that every customer has a route mapping.
assert len(customer_to_route) == instance.n

# Verify that every route has a recorded load.
assert len(route_loads) == instance.n

# Verify the information for every customer.
for customer in range(1, instance.n + 1):

    assert active_routes[customer] == [customer]

    assert customer_to_route[customer] == customer

    assert route_loads[customer] == instance.demands[customer]

# Verify that the combined route loads equal total demand.
assert sum(route_loads.values()) == sum(instance.demands)

print("Route membership tracking tests passed.")

# ==========================================
# ENDPOINT IDENTIFICATION TESTS
# ==========================================

# Create an example route containing four customers.
example_route = [4, 11, 8, 9]

# Verify that the first customer is an endpoint.
assert is_endpoint(example_route, 4) is True
print("First endpoint test passed.")

# Verify that the last customer is an endpoint.
assert is_endpoint(example_route, 9) is True
print("Last endpoint test passed.")

# Verify that interior customers are rejected.
assert is_endpoint(example_route, 11) is False
assert is_endpoint(example_route, 8) is False
print("Interior customer rejection test passed.")

# Verify that customers outside the route are rejected.
assert is_endpoint(example_route, 22) is False
print("Non-member customer rejection test passed.")

# Verify endpoint identification for a singleton route.
assert is_endpoint([4], 4) is True
print("Singleton endpoint test passed.")

# Verify that empty routes have no endpoints.
assert is_endpoint([], 4) is False
print("Empty route endpoint test passed.")


# ==========================================
# MERGE CONDITION TESTS
# ==========================================

# Test 1: Valid merge between customers 4 and 11.
assert can_merge(
    instance,
    4,
    11,
    active_routes,
    customer_to_route,
    route_loads
) is True

print("Valid merge test passed.")


# Test 2: A route cannot merge with itself.
assert can_merge(
    instance,
    4,
    4,
    active_routes,
    customer_to_route,
    route_loads
) is False

print("Same-route rejection test passed.")


# Create separate dictionaries for controlled tests.
test_routes = {
    4: [4, 11, 8],
    22: [22, 9]
}

test_mapping = {
    4: 4,
    11: 4,
    8: 4,
    22: 22,
    9: 22
}

# Calculate the actual loads of the example routes.
test_loads = {
    route_id: sum(
        instance.demands[c]
        for c in route
    )
    for route_id, route in test_routes.items()
}


# Test 3: Different customers within the same route.
assert can_merge(
    instance,
    4,
    8,
    test_routes,
    test_mapping,
    test_loads
) is False

print("Same-route customer test passed.")


# Test 4: Reject an interior customer.
assert can_merge(
    instance,
    11,
    22,
    test_routes,
    test_mapping,
    test_loads
) is False

print("Interior customer merge rejection passed.")


# Test 5: Reject an interior customer in the second route.
assert can_merge(
    instance,
    22,
    11,
    test_routes,
    test_mapping,
    test_loads
) is False

print("Second-route endpoint rejection passed.")


# Test 6: Simulate a combined load exceeding capacity.
capacity_test_loads = {
    4: 60,
    22: 50
}

assert can_merge(
    instance,
    8,
    22,
    test_routes,
    test_mapping,
    capacity_test_loads
) is False

print("Capacity violation rejection passed.")


# Test 7: A combined load equal to capacity is allowed.
capacity_test_loads = {
    4: 60,
    22: 40
}

assert can_merge(
    instance,
    8,
    22,
    test_routes,
    test_mapping,
    capacity_test_loads
) is True

print("Exact capacity merge test passed.")


print("All merge condition tests passed.")

# ==========================================
# ROUTE ORIENTATION TESTS
# ==========================================

# Test 1: Neither route requires reversal.
a, b = orient_routes(
    [4, 11, 8],
    [22, 9, 18],
    8,
    22
)

assert a == [4, 11, 8]
assert b == [22, 9, 18]

print("No reversal test passed.")


# Test 2: Reverse the first route.
a, b = orient_routes(
    [8, 11, 4],
    [22, 9, 18],
    8,
    22
)

assert a == [4, 11, 8]
assert b == [22, 9, 18]

print("First route reversal test passed.")


# Test 3: Reverse the second route.
a, b = orient_routes(
    [4, 11, 8],
    [18, 9, 22],
    8,
    22
)

assert a == [4, 11, 8]
assert b == [22, 9, 18]

print("Second route reversal test passed.")


# Test 4: Reverse both routes.
a, b = orient_routes(
    [8, 11, 4],
    [18, 9, 22],
    8,
    22
)

assert a == [4, 11, 8]
assert b == [22, 9, 18]

print("Both routes reversal test passed.")


# Test 5: Handle singleton routes.
a, b = orient_routes([4], [11], 4, 11)

assert a == [4]
assert b == [11]

print("Singleton route orientation test passed.")


# Test 6: Protect the original routes.
original_a = [8, 11, 4]
original_b = [18, 9, 22]

a, b = orient_routes(
    original_a,
    original_b,
    8,
    22
)

assert original_a == [8, 11, 4]
assert original_b == [18, 9, 22]

assert a is not original_a
assert b is not original_b

print("Original route protection test passed.")


# Test 7: Reject an invalid endpoint.
try:
    orient_routes(
        [4, 11, 8],
        [22, 9, 18],
        11,
        22
    )

except ValueError:
    print("Invalid endpoint rejection test passed.")

else:
    raise AssertionError(
        "Invalid endpoint was not rejected."
    )


print("All route orientation tests passed.")


# ==========================================
# ROUTE MERGING TESTS
# ==========================================

# Create fresh tracking dictionaries for merge tests.
merge_active, merge_mapping, merge_loads = (
    initialize_route_tracking(instance)
)

# Test 1: Merge customers 4 and 11.
success = merge_routes(
    instance,
    4,
    11,
    merge_active,
    merge_mapping,
    merge_loads
)

assert success is True

print("First route merge test passed.")


# Test 2: Verify the merged route.
assert merge_active[4] == [4, 11]

print("Merged route:", merge_active[4])
print("Merged route structure test passed.")


# Test 3: Verify that the obsolete route is removed.
assert 11 not in merge_active
assert 11 not in merge_loads

print("Obsolete route removal test passed.")


# Test 4: Verify the customer-to-route mapping.
assert merge_mapping[4] == 4
assert merge_mapping[11] == 4

print("Customer mapping update test passed.")


# Test 5: Verify the combined route load.
assert merge_loads[4] == 33

print("Merged route load:", merge_loads[4])
print("Combined load test passed.")


# Test 6: Verify the reduction in active routes.
assert len(merge_active) == instance.n - 1

print("Remaining active routes:", len(merge_active))
print("Route count reduction test passed.")


# Test 7: Independently verify transportation savings.
merged_solution = evaluate_solution(
    instance,
    list(merge_active.values())
)

assert merged_solution.cost == 3554.0

print("Cost after first merge:", merged_solution.cost)
print("Transportation savings test passed.")


# Test 8: Reject merging customers already
# belonging to the same route.
success = merge_routes(
    instance,
    4,
    11,
    merge_active,
    merge_mapping,
    merge_loads
)

assert success is False

# Verify that the rejected merge changed nothing.
assert merge_active[4] == [4, 11]
assert merge_loads[4] == 33
assert len(merge_active) == instance.n - 1

print("Invalid repeated merge rejection passed.")


# Test 9: Perform a second merge.
# Connect customer 4 to customer 28.
success = merge_routes(
    instance,
    4,
    28,
    merge_active,
    merge_mapping,
    merge_loads
)

assert success is True

assert merge_active[4] == [11, 4, 28]
assert merge_mapping[28] == 4
assert merge_loads[4] == sum(
    instance.demands[c]
    for c in [11, 4, 28]
)

assert 28 not in merge_active
assert 28 not in merge_loads

assert len(merge_active) == instance.n - 2

print("Second merged route:", merge_active[4])
print("Second merged route load:", merge_loads[4])

print("Consecutive route merge test passed.")


# Test 10: Independently verify the second merge cost.
merged_solution = evaluate_solution(
    instance,
    list(merge_active.values())
)

assert merged_solution.cost == 3384.0

print("Cost after second merge:", merged_solution.cost)
print("Second transportation savings test passed.")


# Test 11: Verify that all customers are preserved.
all_customers = [
    customer
    for route in merge_active.values()
    for customer in route
]

assert len(all_customers) == instance.n

assert set(all_customers) == set(
    range(1, instance.n + 1)
)

assert sum(merge_loads.values()) == sum(instance.demands)

print("Customer and demand preservation test passed.")

print("All route merging tests passed.")

# ==========================================
# COMPLETE CLARKE-WRIGHT ALGORITHM TESTS
# ==========================================

# Execute the complete Clarke-Wright algorithm.
cw_solution = clarke_wright(instance)

print("=" * 50)
print("CLARKE-WRIGHT ALGORITHM RESULTS")
print("=" * 50)

print("Instance:", instance.name)
print("Number of customers:", instance.n)
print("Vehicle capacity:", instance.capacity)
print("Vehicle limit:", instance.vehicle_limit)

# Display each route and its corresponding load.
for index, route in enumerate(cw_solution.routes):

    print(
        "Route", index + 1,
        ":", route,
        "| Load:", cw_solution.route_loads[index]
    )

# Display overall solution information.
print("Vehicles used:", len(cw_solution.routes))
print("Total transportation cost:", cw_solution.cost)
print("Solution feasible:", cw_solution.feasible)

# Verify that all customers are preserved.
all_customers = [
    customer
    for route in cw_solution.routes
    for customer in route
]

assert len(all_customers) == instance.n

assert set(all_customers) == set(
    range(1, instance.n + 1)
)

print("Customer coverage test passed.")

# Verify that every route respects vehicle capacity.
assert all(
    load <= instance.capacity
    for load in cw_solution.route_loads
)

print("Vehicle capacity test passed.")

# Verify that all customer demand is preserved.
assert (
    sum(cw_solution.route_loads)
    == sum(instance.demands)
)

print("Demand preservation test passed.")

# Independently verify the returned solution.
checked_solution = evaluate_solution(
    instance,
    cw_solution.routes
)

assert cw_solution.cost == checked_solution.cost
assert cw_solution.feasible == checked_solution.feasible
assert cw_solution.route_loads == checked_solution.route_loads

print("Independent validation test passed.")

# Verify that transportation cost has improved.
assert cw_solution.cost < solution.cost

print("Transportation improvement test passed.")

# Calculate improvement over the initial solution.
improvement = (
    (solution.cost - cw_solution.cost)
    / solution.cost
) * 100

print("Initial cost:", solution.cost)
print("Cost improvement:", round(improvement, 2), "%")

# Check the vehicle limit.
if len(cw_solution.routes) <= instance.vehicle_limit:

    print("Vehicle limit satisfied.")

else:

    print("WARNING: Vehicle limit exceeded.")
    print("Fleet-limit repair may be required.")

# Calculate the percentage gap from the best-known cost.
if instance.bks is not None and cw_solution.feasible:

    gap = (
        (cw_solution.cost - instance.bks)
        / instance.bks
    ) * 100

    print("Best-known cost:", instance.bks)
    print("BKS gap:", round(gap, 2), "%")

print("Complete Clarke-Wright algorithm tests passed.")


# ==========================================
# FINAL TEST RESULTS
# ==========================================

print("=" * 50)
print("All Clarke-Wright tests passed.")
