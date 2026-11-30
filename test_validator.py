
from src.parser import parse_instance
from src.validator import (
    calculate_route_load,
    calculate_route_cost,
    calculate_total_cost,
    is_feasible,
    evaluate_solution
)

# Load the first benchmark.
instance = parse_instance("data/benchmarks/A-n32-k5.vrp")


# ==========================================
# ROUTE LOAD AND COST TESTS
# ==========================================

# Define a sample route.
route = [1, 2, 3]

# Calculate route load and transportation cost.
load = calculate_route_load(instance, route)
cost = calculate_route_cost(instance, route)

print("Route:", route)
print("Route load:", load)
print("Vehicle capacity:", instance.capacity)
print("Route cost:", cost)

# Verify the route load.
assert load == 46
print("Route load test passed.")

# Verify the route cost.
assert cost == 174.0
print("Route cost test passed.")

# Test an empty route.
assert calculate_route_cost(instance, []) == 0.0
print("Empty route cost test passed.")

# Test a route containing only one customer.
assert calculate_route_cost(instance, [1]) == 70.0
print("Single customer route cost test passed.")

# Define multiple vehicle routes for cost testing.
routes = [[1, 2, 3], [1]]

# Calculate the combined transportation cost.
total_cost = calculate_total_cost(instance, routes)

print("Routes:", routes)
print("Total solution cost:", total_cost)

# Expected cost: 174 + 70 = 244.
assert total_cost == 244.0
print("Total solution cost test passed.")

# Test a solution containing no routes.
assert calculate_total_cost(instance, []) == 0.0
print("Empty solution cost test passed.")


# ==========================================
# FEASIBLE REFERENCE SOLUTION
# ==========================================

# Create a list containing every customer.
all_customers = list(range(1, instance.n + 1))

# Construct a solution satisfying all CVRP constraints.
feasible_routes = [
    [1, 2, 4, 7, 19, 18],
    [3, 5, 6, 8, 9, 10, 11, 12, 14],
    [13, 15, 16, 17, 20, 21],
    [22, 23, 24, 25, 26, 27],
    [28, 29, 30, 31]
]

# Verify that the complete solution is feasible.
assert is_feasible(instance, feasible_routes) is True
print("Complete customer coverage test passed.")


# ==========================================
# CUSTOMER ID VALIDATION
# ==========================================

# Test a route containing the depot.
assert is_feasible(instance, [[0, 1, 2]]) is False
print("Depot rejection test passed.")

# Test an out-of-range customer ID.
assert is_feasible(instance, [[1, 2, 32]]) is False
print("Out-of-range customer ID test passed.")

# Test a negative customer ID.
assert is_feasible(instance, [[1, -1, 3]]) is False
print("Negative customer ID test passed.")

# Test a non-integer customer ID.
assert is_feasible(instance, [[1, 2.5, 3]]) is False  # pyright: ignore[reportArgumentType]
print("Non-integer customer ID test passed.")


# ==========================================
# CUSTOMER COVERAGE AND UNIQUENESS
# ==========================================

# Test a duplicate customer within the same route.
duplicate_routes = [
    route.copy() for route in feasible_routes
]

duplicate_routes[-1].append(28)

assert is_feasible(instance, duplicate_routes) is False
print("Duplicate customer within route test passed.")

# Test a duplicate customer across different routes.
duplicate_routes = [
    route.copy() for route in feasible_routes
]

duplicate_routes[-1].append(18)

assert is_feasible(instance, duplicate_routes) is False
print("Duplicate customer across routes test passed.")

# Remove one customer from an otherwise feasible solution.
missing_routes = [
    route.copy() for route in feasible_routes
]

missing_routes[-1].pop()

assert is_feasible(instance, missing_routes) is False
print("Missing customer test passed.")

# Test a solution containing no routes.
assert is_feasible(instance, []) is False
print("Empty solution feasibility test passed.")


# ==========================================
# VEHICLE CAPACITY VALIDATION
# ==========================================

# Assign all customers to one overloaded vehicle.
assert is_feasible(instance, [all_customers]) is False
print("Vehicle overload rejection test passed.")

# The first route carries exactly 100 units.
exact_capacity_route = feasible_routes[0]

# Calculate its total load.
exact_load = calculate_route_load(
    instance,
    exact_capacity_route
)

print("Exact capacity route load:", exact_load)

# Verify that the load equals the maximum capacity.
assert exact_load == instance.capacity

# Verify that the complete solution remains feasible.
assert is_feasible(instance, feasible_routes) is True
print("Exact vehicle capacity test passed.")


# ==========================================
# VEHICLE LIMIT VALIDATION
# ==========================================

# Test a solution using exactly the allowed number of vehicles.
assert len(feasible_routes) == instance.vehicle_limit
assert is_feasible(instance, feasible_routes) is True

print("Exact vehicle limit test passed.")

# Split the final route to create an additional vehicle.
# Customer coverage and capacity remain valid.
excess_vehicle_routes = feasible_routes[:-1] + [
    [28, 29],
    [30, 31]
]

assert is_feasible(instance, excess_vehicle_routes) is False
print("Excess vehicle limit rejection test passed.")

# Empty routes represent unused vehicles.
assert is_feasible(
    instance,
    feasible_routes + [[], []]
) is True

print("Unused vehicle test passed.")


# ==========================================
# FINAL RESULTS
# ==========================================

# Calculate the load of each vehicle.
route_loads = [
    calculate_route_load(instance, route)
    for route in feasible_routes
]

# Verify the total demand.
assert sum(route_loads) == sum(instance.demands)

# Verify that no vehicle exceeds its capacity.
assert all(
    load <= instance.capacity
    for load in route_loads
)

print("Feasible solution route loads:", route_loads)
print("Total demand:", sum(route_loads))

print("=" * 50)
print("All validator tests passed.")

# ==========================================
# SOLUTION OBJECT EVALUATION
# ==========================================

# Evaluate the feasible reference solution.
solution = evaluate_solution(
    instance,
    feasible_routes
)

# Display the independently evaluated results.
print("Evaluated routes:", solution.routes)
print("Evaluated route loads:", solution.route_loads)
print("Evaluated solution cost:", solution.cost)
print("Solution feasible:", solution.feasible)

# Verify the returned Solution object.
assert solution.feasible is True
assert solution.routes == feasible_routes
assert solution.route_loads == [100, 93, 95, 82, 40]

assert solution.cost == calculate_total_cost(
    instance,
    feasible_routes
)

print("Feasible solution evaluation test passed.")

# Evaluate a solution exceeding vehicle capacity.
overloaded_solution = evaluate_solution(
    instance,
    [all_customers]
)

assert overloaded_solution.feasible is False
assert overloaded_solution.route_loads == [410]

print("Infeasible solution evaluation test passed.")

# Evaluate a solution containing an invalid customer ID.
invalid_solution = evaluate_solution(
    instance,
    [[1, 2, 32]]
)

assert invalid_solution.feasible is False
assert invalid_solution.cost == float("inf")
assert invalid_solution.route_loads == []

print("Invalid customer evaluation test passed.")

# Verify that the evaluated routes are independent copies.
assert solution.routes is not feasible_routes
assert solution.routes[0] is not feasible_routes[0]

print("Route copy test passed.")

print("=" * 50)
print("All solution evaluation tests passed.")
