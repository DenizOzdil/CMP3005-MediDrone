from src.instance import Instance
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import math


from src.medidrone_generator import (
    TEAM_SEED,
    NUM_CLUSTERS,
    NUM_CUSTOMERS,
    AREA_SIZE,
    BOSPHORUS_X,
    CROSSING_PENALTY,
    DEPOT,
    CLUSTERED_CUSTOMERS,
    UNIFORM_CUSTOMERS,
    CLUSTER_STD_DEV,
    MIN_DEMAND,
    MAX_DEMAND,
    VEHICLE_CAPACITY,
    generate_cluster_centers,
    generate_clustered_customers,
    generate_uniform_customers,
    generate_customer_demands,
    calculate_vehicle_limit,
    get_side,
    calculate_euclidean_distance,
    calculate_medidrone_distance,
    build_distance_matrix,
    generate_medidrone_instance,
    save_medidrone_instance,
    load_medidrone_instance
)


print("=" * 50)
print("MEDIDRONE CLUSTER CENTER TESTS")


# Initialize the team-specific random generator.
rng = random.Random(TEAM_SEED)

# Generate cluster centers.
centers = generate_cluster_centers(rng)

print("Team seed:", TEAM_SEED)
print("Number of clusters:", len(centers))


# Display the generated cluster centers.
for index, (x, y) in enumerate(centers):

    side = (
        "European"
        if x < BOSPHORUS_X
        else "Asian"
    )

    print(
        "Cluster", index + 1,
        "| x:", round(x, 2),
        "| y:", round(y, 2),
        "| Side:", side
    )


# Test 1: Verify the number of cluster centers.
assert len(centers) == NUM_CLUSTERS

print("Cluster count test passed.")


# Test 2: Verify the coordinate boundaries.
assert all(
    0 <= x <= AREA_SIZE
    and 0 <= y <= AREA_SIZE
    for x, y in centers
)

print("Coordinate boundary test passed.")


# Test 3: Verify European cluster count.
european_count = sum(
    1 for x, y in centers
    if x < BOSPHORUS_X
)

assert european_count == 2

print("European cluster count test passed.")


# Test 4: Verify Asian cluster count.
asian_count = sum(
    1 for x, y in centers
    if x >= BOSPHORUS_X
)

assert asian_count == 3

print("Asian cluster count test passed.")


# Test 5: Verify reproducibility.
second_rng = random.Random(TEAM_SEED)

second_centers = generate_cluster_centers(
    second_rng
)

assert centers == second_centers

print("Reproducibility test passed.")


print("=" * 50)
print("All cluster center tests passed.")

# ==========================================
# CLUSTERED CUSTOMER GENERATION TESTS
# ==========================================

print("=" * 50)
print("CLUSTERED CUSTOMER GENERATION TESTS")


# Continue using the same random generator
# that was used to generate the cluster centers.
clustered_customers = generate_clustered_customers(
    rng,
    centers
)

print("Total clustered customers:", len(clustered_customers))
print("Cluster standard deviation:", CLUSTER_STD_DEV)


# Test 1: Verify the total number of customers.
assert len(clustered_customers) == CLUSTERED_CUSTOMERS

print("Clustered customer count test passed.")


# Test 2: Verify all coordinate boundaries.
assert all(
    0 <= x <= AREA_SIZE
    and 0 <= y <= AREA_SIZE
    for x, y in clustered_customers
)

print("Customer coordinate boundary test passed.")


# Test 3: Verify European customer count.
european_customers = sum(
    1
    for x, y in clustered_customers
    if x < BOSPHORUS_X
)

assert european_customers == 32

print("European clustered customers:", european_customers)
print("European customer count test passed.")


# Test 4: Verify Asian customer count.
asian_customers = sum(
    1
    for x, y in clustered_customers
    if x >= BOSPHORUS_X
)

assert asian_customers == 48

print("Asian clustered customers:", asian_customers)
print("Asian customer count test passed.")


# Test 5: Verify complete reproducibility.
reproduction_rng = random.Random(TEAM_SEED)

reproduced_centers = generate_cluster_centers(
    reproduction_rng
)

reproduced_customers = generate_clustered_customers(
    reproduction_rng,
    reproduced_centers
)

assert clustered_customers == reproduced_customers

print("Clustered customer reproducibility test passed.")


# Test 6: Verify a different seed produces
# different customer coordinates.
different_rng = random.Random(TEAM_SEED + 1)

different_centers = generate_cluster_centers(
    different_rng
)

different_customers = generate_clustered_customers(
    different_rng,
    different_centers
)

assert clustered_customers != different_customers

print("Different seed test passed.")


# Test 7: Verify customer coordinate uniqueness.
assert len(set(clustered_customers)) == CLUSTERED_CUSTOMERS

print("Customer uniqueness test passed.")


# Display the first five generated customers.
print("=" * 50)
print("FIRST FIVE CLUSTERED CUSTOMERS")

for index, (x, y) in enumerate(
    clustered_customers[:5]
):

    print(
        "Customer", index + 1,
        "| x:", round(x, 2),
        "| y:", round(y, 2)
    )


print("=" * 50)
print("All clustered customer tests passed.")

# ==========================================
# UNIFORM CUSTOMER GENERATION TESTS
# ==========================================

print("=" * 50)
print("UNIFORM CUSTOMER GENERATION TESTS")


# Continue using the same random generator.
uniform_customers = generate_uniform_customers(rng)

print("Uniform customers:", len(uniform_customers))


# Test 1: Verify the number of uniform customers.
assert len(uniform_customers) == UNIFORM_CUSTOMERS

print("Uniform customer count test passed.")


# Test 2: Verify coordinate boundaries.
assert all(
    0 <= x <= AREA_SIZE
    and 0 <= y <= AREA_SIZE
    for x, y in uniform_customers
)

print("Uniform coordinate boundary test passed.")


# Test 3: Count customers on both sides.
uniform_european = sum(
    1
    for x, y in uniform_customers
    if x < BOSPHORUS_X
)

uniform_asian = sum(
    1
    for x, y in uniform_customers
    if x >= BOSPHORUS_X
)

assert (
    uniform_european + uniform_asian
    == UNIFORM_CUSTOMERS
)

print("European uniform customers:", uniform_european)
print("Asian uniform customers:", uniform_asian)

print("Uniform side classification test passed.")


# Test 4: Verify reproducibility of the entire sequence.
reproduction_rng = random.Random(TEAM_SEED)

reproduced_centers = generate_cluster_centers(
    reproduction_rng
)

reproduced_clustered = generate_clustered_customers(
    reproduction_rng,
    reproduced_centers
)

reproduced_uniform = generate_uniform_customers(
    reproduction_rng
)

assert clustered_customers == reproduced_clustered
assert uniform_customers == reproduced_uniform

print("Uniform customer reproducibility test passed.")


# Test 5: Verify uniform customer uniqueness.
assert len(set(uniform_customers)) == UNIFORM_CUSTOMERS

print("Uniform customer uniqueness test passed.")


# Combine clustered and uniform customers.
all_customers = clustered_customers + uniform_customers


# Test 6: Verify the complete customer count.
assert len(all_customers) == NUM_CUSTOMERS

print("Total customer count test passed.")


# Test 7: Verify uniqueness across both distributions.
assert len(set(all_customers)) == NUM_CUSTOMERS

print("Complete customer uniqueness test passed.")


# Test 8: Verify all customer coordinates.
assert all(
    0 <= x <= AREA_SIZE
    and 0 <= y <= AREA_SIZE
    for x, y in all_customers
)

print("Complete coordinate boundary test passed.")


# Display the first five uniform customers.
print("=" * 50)
print("FIRST FIVE UNIFORM CUSTOMERS")

for index, (x, y) in enumerate(uniform_customers[:5]):

    print(
        "Customer", CLUSTERED_CUSTOMERS + index + 1,
        "| x:", round(x, 2),
        "| y:", round(y, 2)
    )


# Display the final geographical distribution.
print("=" * 50)
print("COMPLETE CUSTOMER DISTRIBUTION")

print("Clustered customers:", len(clustered_customers))
print("Uniform customers:", len(uniform_customers))
print("Total customers:", len(all_customers))

print(
    "Total European customers:",
    european_customers + uniform_european
)

print(
    "Total Asian customers:",
    asian_customers + uniform_asian
)

print("=" * 50)
print("All uniform customer tests passed.")

# ==========================================
# CUSTOMER DEMAND GENERATION TESTS
# ==========================================

print("=" * 50)
print("CUSTOMER DEMAND GENERATION TESTS")


# Continue using the same random generator
# after completing customer coordinate generation.
demands = generate_customer_demands(rng)


# Test 1: Verify the demand list length.
# Include the depot and all 100 customers.
assert len(demands) == NUM_CUSTOMERS + 1

print("Demand list length test passed.")


# Test 2: Verify the depot demand.
assert demands[0] == 0

print("Depot demand test passed.")


# Test 3: Verify customer demand boundaries.
assert all(
    MIN_DEMAND <= demand <= MAX_DEMAND
    for demand in demands[1:]
)

print("Customer demand boundary test passed.")


# Test 4: Verify that all demands are integers.
assert all(
    type(demand) is int
    for demand in demands
)

print("Integer demand test passed.")


# Test 5: Verify that every individual customer
# can be served by a single vehicle.
assert all(
    demand <= VEHICLE_CAPACITY
    for demand in demands[1:]
)

print("Individual capacity test passed.")


# Test 6: Verify complete reproducibility.
# Reproduce the entire random generation sequence.
demand_rng = random.Random(TEAM_SEED)

demand_centers = generate_cluster_centers(
    demand_rng
)

demand_clustered = generate_clustered_customers(
    demand_rng,
    demand_centers
)

demand_uniform = generate_uniform_customers(
    demand_rng
)

reproduced_demands = generate_customer_demands(
    demand_rng
)

assert demands == reproduced_demands

print("Customer demand reproducibility test passed.")


# Test 7: Verify that the coordinates and demands
# use the same customer indexing convention.
coordinates = [(500.0, 500.0)] + all_customers

assert len(coordinates) == len(demands)

print("Coordinate-demand alignment test passed.")


# Calculate the total customer demand.
total_demand = sum(demands)

# Calculate the average customer demand.
average_demand = total_demand / NUM_CUSTOMERS


# Display the first ten customer demands.
print("=" * 50)
print("FIRST TEN CUSTOMER DEMANDS")

for customer in range(1, 11):

    print(
        "Customer:", customer,
        "| Demand:", demands[customer]
    )


# Display demand statistics.
print("=" * 50)
print("CUSTOMER DEMAND STATISTICS")

print("Total customers:", NUM_CUSTOMERS)
print("Depot demand:", demands[0])
print("Total demand:", total_demand)
print("Average demand:", round(average_demand, 2))
print("Minimum demand:", min(demands[1:]))
print("Maximum demand:", max(demands[1:]))


# Calculate the total demand on each side.
european_demand = sum(
    demands[customer]
    for customer in range(1, NUM_CUSTOMERS + 1)
    if coordinates[customer][0] < BOSPHORUS_X
)

asian_demand = sum(
    demands[customer]
    for customer in range(1, NUM_CUSTOMERS + 1)
    if coordinates[customer][0] >= BOSPHORUS_X
)

assert european_demand + asian_demand == total_demand

print("European customer demand:", european_demand)
print("Asian customer demand:", asian_demand)

print("Geographical demand preservation test passed.")

print("=" * 50)
print("All customer demand tests passed.")

# ==========================================
# VEHICLE LIMIT CALCULATION TESTS
# ==========================================

print("=" * 50)
print("VEHICLE LIMIT CALCULATION TESTS")


# Calculate the vehicle limit for our actual instance.
vehicle_limit = calculate_vehicle_limit(demands)

print("Total customer demand:", total_demand)
print("Vehicle capacity:", VEHICLE_CAPACITY)
print("Vehicle limit:", vehicle_limit)


# Test 1: Verify the actual MediDrone vehicle limit.
assert vehicle_limit == 19

print("Actual vehicle limit test passed.")


# Test 2: Verify that the vehicle limit is an integer.
assert type(vehicle_limit) is int

print("Integer vehicle limit test passed.")


# Test 3: Verify that total fleet capacity
# is sufficient to cover total demand.
fleet_capacity = vehicle_limit * VEHICLE_CAPACITY

assert fleet_capacity >= total_demand

print("Fleet capacity test passed.")


# Test 4: Verify that removing the extra vehicle
# still provides sufficient aggregate capacity.
minimum_capacity = (
    (vehicle_limit - 1) * VEHICLE_CAPACITY
)

assert minimum_capacity >= total_demand

print("Capacity lower bound test passed.")


# Test 5: Verify that one fewer vehicle than
# the capacity lower bound is insufficient.
insufficient_capacity = (
    (vehicle_limit - 2) * VEHICLE_CAPACITY
)

assert insufficient_capacity < total_demand

print("Minimum capacity requirement test passed.")


# Test 6: Verify an exact capacity multiple.
# Total demand = 100.
# Minimum vehicles = 1.
# Vehicle limit = 2.
assert calculate_vehicle_limit(
    [0, 25, 25, 25, 25]
) == 2

print("Exact capacity multiple test passed.")


# Test 7: Verify demand just above capacity.
# Total demand = 101.
# Minimum vehicles = 2.
# Vehicle limit = 3.
assert calculate_vehicle_limit(
    [0, 25, 25, 25, 26]
) == 3

print("Capacity rounding test passed.")


# Test 8: Verify demand below vehicle capacity.
assert calculate_vehicle_limit(
    [0, 10, 20, 30]
) == 2

print("Small demand test passed.")


# Test 9: Verify reproducibility.
assert (
    calculate_vehicle_limit(reproduced_demands)
    == vehicle_limit
)

print("Vehicle limit reproducibility test passed.")


# Calculate remaining fleet capacity.
spare_capacity = fleet_capacity - total_demand

capacity_utilization = (
    total_demand / fleet_capacity
) * 100


print("=" * 50)
print("MEDIDRONE FLEET STATISTICS")

print("Total demand:", total_demand)
print("Vehicle capacity:", VEHICLE_CAPACITY)
print("Minimum vehicles:", vehicle_limit - 1)
print("Maximum vehicles:", vehicle_limit)
print("Total fleet capacity:", fleet_capacity)
print("Spare fleet capacity:", spare_capacity)

print(
    "Capacity utilization:",
    round(capacity_utilization, 2),
    "%"
)

print("=" * 50)
print("All vehicle limit tests passed.")

# ==========================================
# BOSPHORUS DISTANCE CALCULATION TESTS
# ==========================================

print("=" * 50)
print("BOSPHORUS DISTANCE CALCULATION TESTS")


# Define sample locations.
european_a = (200.0, 750.0)
european_b = (200.0, 250.0)

asian_a = (800.0, 250.0)
asian_b = (800.0, 750.0)


# Test 1: Verify European side classification.
assert get_side(european_a) == "European"

print("European side classification test passed.")


# Test 2: Verify Asian side classification.
assert get_side(asian_a) == "Asian"

print("Asian side classification test passed.")


# Test 3: Verify the depot boundary convention.
assert get_side(DEPOT) == "Asian"

print("Depot classification test passed.")


# Test 4: Verify the basic Euclidean distance.
assert math.isclose(
    calculate_euclidean_distance(
        (0.0, 0.0),
        (3.0, 4.0)
    ),
    5.0
)

print("Euclidean distance test passed.")


# Test 5: Verify same-side European distance.
assert math.isclose(
    calculate_medidrone_distance(
        european_a,
        european_b
    ),
    500.0
)

print("European same-side distance test passed.")


# Test 6: Verify same-side Asian distance.
assert math.isclose(
    calculate_medidrone_distance(
        asian_a,
        asian_b
    ),
    500.0
)

print("Asian same-side distance test passed.")


# Test 7: Verify the crossing penalty.
assert math.isclose(
    calculate_medidrone_distance(
        european_b,
        asian_a
    ),
    600.0 + CROSSING_PENALTY
)

print("Bosphorus crossing penalty test passed.")


# Test 8: Verify distance symmetry.
assert math.isclose(
    calculate_medidrone_distance(
        european_b,
        asian_a
    ),
    calculate_medidrone_distance(
        asian_a,
        european_b
    )
)

print("Distance symmetry test passed.")


# Test 9: Verify zero self-distance.
assert math.isclose(
    calculate_medidrone_distance(
        european_a,
        european_a
    ),
    0.0
)

print("Zero self-distance test passed.")


# Test 10: Verify depot-to-European travel.
assert math.isclose(
    calculate_medidrone_distance(
        DEPOT,
        (100.0, 500.0)
    ),
    550.0
)

print("Depot-to-European distance test passed.")


# Test 11: Verify depot-to-Asian travel.
assert math.isclose(
    calculate_medidrone_distance(
        DEPOT,
        (900.0, 500.0)
    ),
    400.0
)

print("Depot-to-Asian distance test passed.")


# Test 12: Verify that distances are not rounded.
assert math.isclose(
    calculate_medidrone_distance(
        (100.0, 100.0),
        (101.0, 101.0)
    ),
    math.sqrt(2)
)

print("Unrounded distance test passed.")


# Test 13: Verify distances are non-negative.
sample_points = [
    european_a,
    european_b,
    asian_a,
    asian_b,
    DEPOT
]

for point_a in sample_points:
    for point_b in sample_points:

        assert calculate_medidrone_distance(
            point_a,
            point_b
        ) >= 0

print("Non-negative distance test passed.")


# Test 14: Verify triangle inequality
# across all sample point combinations.
for point_a in sample_points:
    for point_b in sample_points:
        for point_c in sample_points:

            direct_distance = (
                calculate_medidrone_distance(
                    point_a,
                    point_c
                )
            )

            indirect_distance = (
                calculate_medidrone_distance(
                    point_a,
                    point_b
                )
                +
                calculate_medidrone_distance(
                    point_b,
                    point_c
                )
            )

            # Allow a small floating-point tolerance.
            assert (
                direct_distance
                <= indirect_distance + 1e-9
            )

print("Sample triangle inequality test passed.")


print("=" * 50)
print("All Bosphorus distance tests passed.")

# ==========================================
# DISTANCE MATRIX CONSTRUCTION TESTS
# ==========================================

print("=" * 50)
print("DISTANCE MATRIX CONSTRUCTION TESTS")


# Combine the depot with all generated customers.
coordinates = [DEPOT] + all_customers

# Build the complete distance matrix.
distances = build_distance_matrix(coordinates)

num_locations = NUM_CUSTOMERS + 1


# Test 1: Verify the number of matrix rows.
assert len(distances) == num_locations

print("Matrix row count test passed.")


# Test 2: Verify the number of columns.
assert all(
    len(row) == num_locations
    for row in distances
)

print("Matrix column count test passed.")


# Test 3: Verify that all rows are independent.
assert len({
    id(row) for row in distances
}) == num_locations

print("Independent matrix rows test passed.")


# Test 4: Verify the zero diagonal.
for i in range(num_locations):

    assert distances[i][i] == 0.0

print("Zero diagonal test passed.")


# Test 5: Verify matrix symmetry.
for i in range(num_locations):

    for j in range(num_locations):

        assert distances[i][j] == distances[j][i]

print("Matrix symmetry test passed.")


# Test 6: Verify non-negative distances.
for row in distances:

    assert all(
        distance >= 0
        for distance in row
    )

print("Non-negative matrix distances test passed.")


# Test 7: Verify positive distances between
# distinct locations.
for i in range(num_locations):

    for j in range(i + 1, num_locations):

        assert distances[i][j] > 0

print("Distinct location distance test passed.")


# Test 8: Independently verify all distances
# using the Euclidean formula and crossing penalty.
for i in range(num_locations):

    for j in range(num_locations):

        x1, y1 = coordinates[i]
        x2, y2 = coordinates[j]

        # Independently calculate Euclidean distance.
        expected_distance = math.hypot(
            x1 - x2,
            y1 - y2
        )

        # Independently determine whether
        # the locations are on different sides.
        if (x1 < BOSPHORUS_X) != (x2 < BOSPHORUS_X):

            expected_distance += CROSSING_PENALTY

        assert math.isclose(
            distances[i][j],
            expected_distance,
            rel_tol=1e-9,
            abs_tol=1e-9
        )

print("Independent distance verification passed.")


# Test 9: Verify complete matrix reproducibility.
reproduced_distances = build_distance_matrix(
    coordinates
)

assert distances == reproduced_distances

print("Distance matrix reproducibility test passed.")


# Test 10: Verify triangle inequality
# across every ordered location combination.
triangle_checks = 0

for i in range(num_locations):

    for j in range(num_locations):

        for k in range(num_locations):

            assert (
                distances[i][k]
                <= distances[i][j]
                + distances[j][k]
                + 1e-9
            )

            triangle_checks += 1

print("Complete triangle inequality test passed.")
print("Triangle inequality checks:", triangle_checks)


# Test 11: Verify a small known distance matrix.
small_coordinates = [
    (500.0, 500.0),
    (100.0, 500.0),
    (900.0, 500.0)
]

expected_small_matrix = [
    [0.0, 550.0, 400.0],
    [550.0, 0.0, 950.0],
    [400.0, 950.0, 0.0]
]

assert (
    build_distance_matrix(small_coordinates)
    == expected_small_matrix
)

print("Known distance matrix test passed.")


# Display the first six rows and columns.
print("=" * 50)
print("FIRST 6 x 6 DISTANCE MATRIX")

for row in distances[:6]:

    print(
        [round(distance, 2) for distance in row[:6]]
    )


# Calculate matrix statistics.
matrix_elements = num_locations ** 2

unique_pairs = (
    num_locations * (num_locations - 1)
) // 2

maximum_distance = max(
    max(row) for row in distances
)

minimum_positive_distance = min(
    distance
    for row in distances
    for distance in row
    if distance > 0
)


print("=" * 50)
print("DISTANCE MATRIX STATISTICS")

print("Total locations:", num_locations)
print("Matrix rows:", len(distances))
print("Matrix columns:", len(distances[0]))
print("Total matrix elements:", matrix_elements)
print("Unique location pairs:", unique_pairs)

print(
    "Maximum distance:",
    round(maximum_distance, 2)
)

print(
    "Minimum positive distance:",
    round(minimum_positive_distance, 2)
)

print("=" * 50)
print("All distance matrix tests passed.")

# ==========================================
# COMPLETE MEDIDRONE INSTANCE TESTS
# ==========================================

print("=" * 50)
print("COMPLETE MEDIDRONE INSTANCE TESTS")


# Generate the complete official team instance.
instance = generate_medidrone_instance()


# Test 1: Verify the returned object type.
assert isinstance(instance, Instance)

print("Instance object type test passed.")


# Test 2: Verify the instance name.
assert instance.name == "MediDrone-4686"

print("Instance name test passed.")


# Test 3: Verify the customer count.
assert instance.n == NUM_CUSTOMERS
assert instance.n == 100

print("Instance customer count test passed.")


# Test 4: Verify the depot coordinates and demand.
assert instance.coordinates[0] == DEPOT
assert instance.demands[0] == 0

print("Instance depot test passed.")


# Test 5: Verify the coordinate list.
assert len(instance.coordinates) == 101

# Compare against our independently generated
# coordinates from the previous tests.
assert instance.coordinates == coordinates

print("Instance coordinate verification passed.")


# Test 6: Verify the customer demand list.
assert len(instance.demands) == 101
assert instance.demands == demands
assert sum(instance.demands) == 1705

print("Instance demand verification passed.")


# Test 7: Verify vehicle capacity.
assert instance.capacity == VEHICLE_CAPACITY
assert instance.capacity == 100

print("Instance vehicle capacity test passed.")


# Test 8: Verify the vehicle limit.
assert instance.vehicle_limit == vehicle_limit
assert instance.vehicle_limit == 19

print("Instance vehicle limit test passed.")


# Test 9: Verify the entire distance matrix.
assert len(instance.distances) == 101

assert all(
    len(row) == 101
    for row in instance.distances
)

assert instance.distances == distances

print("Instance distance matrix verification passed.")


# Test 10: Verify that no unsupported BKS
# value has been assigned.
assert instance.bks is None

print("Instance BKS test passed.")


# Test 11: Verify complete reproducibility.
second_instance = generate_medidrone_instance()

assert instance.name == second_instance.name
assert instance.n == second_instance.n

assert (
    instance.coordinates
    == second_instance.coordinates
)

assert instance.demands == second_instance.demands

assert instance.capacity == second_instance.capacity

assert (
    instance.vehicle_limit
    == second_instance.vehicle_limit
)

assert (
    instance.distances
    == second_instance.distances
)

assert instance.bks == second_instance.bks

print("Complete instance reproducibility test passed.")


# Test 12: Verify explicit seed behavior.
explicit_instance = generate_medidrone_instance(
    TEAM_SEED
)

assert instance == explicit_instance

print("Explicit seed test passed.")


# Test 13: Verify different seed behavior.
different_instance = generate_medidrone_instance(
    TEAM_SEED + 1
)

assert different_instance.name == "MediDrone-4687"

assert (
    instance.coordinates
    != different_instance.coordinates
)

assert (
    instance.demands
    != different_instance.demands
)

assert (
    instance.distances
    != different_instance.distances
)

print("Different instance seed test passed.")


# Test 14: Verify that independently generated
# instances do not share mutable lists.
assert (
    instance.coordinates
    is not second_instance.coordinates
)

assert (
    instance.demands
    is not second_instance.demands
)

assert (
    instance.distances
    is not second_instance.distances
)

assert all(
    row_a is not row_b
    for row_a, row_b in zip(
        instance.distances,
        second_instance.distances
    )
)

print("Independent instance storage test passed.")


# Display the final instance statistics.
print("=" * 50)
print("FINAL MEDIDRONE INSTANCE STATISTICS")

print("Instance name:", instance.name)
print("Team seed:", TEAM_SEED)
print("Customers:", instance.n)
print("Depot:", instance.coordinates[0])
print("Total locations:", len(instance.coordinates))
print("Total demand:", sum(instance.demands))
print("Vehicle capacity:", instance.capacity)
print("Vehicle limit:", instance.vehicle_limit)
print("Distance matrix rows:", len(instance.distances))
print("Distance matrix columns:", len(instance.distances[0]))
print("Best-known solution:", instance.bks)

print("=" * 50)
print("All complete MediDrone instance tests passed.")

# ==========================================
# MEDIDRONE INSTANCE PERSISTENCE TESTS
# ==========================================

print("=" * 50)
print("MEDIDRONE INSTANCE PERSISTENCE TESTS")


# Create a temporary directory for testing.
# It is automatically removed after the tests.
with TemporaryDirectory() as temp_directory:

    # Define a temporary dataset file path.
    test_path = (
        Path(temp_directory)
        / "data"
        / "MediDrone-4686.json"
    )

    # Save our previously generated instance.
    save_medidrone_instance(
        instance,
        str(test_path)
    )


    # Test 1: Verify that the file exists.
    assert test_path.is_file()

    print("Instance file creation test passed.")


    # Test 2: Verify that the file is not empty.
    assert test_path.stat().st_size > 0

    print("Non-empty instance file test passed.")


    # Load the saved instance.
    loaded_instance = load_medidrone_instance(
        str(test_path)
    )


    # Test 3: Verify the loaded object type.
    assert isinstance(
        loaded_instance,
        Instance
    )

    print("Loaded instance type test passed.")


    # Test 4: Verify the instance name.
    assert loaded_instance.name == instance.name

    print("Loaded instance name test passed.")


    # Test 5: Verify the customer count.
    assert loaded_instance.n == instance.n

    print("Loaded customer count test passed.")


    # Test 6: Verify all customer coordinates.
    assert (
        loaded_instance.coordinates
        == instance.coordinates
    )

    print("Loaded coordinate verification passed.")


    # Test 7: Verify coordinate data types.
    assert all(
        isinstance(coordinate, tuple)
        for coordinate in loaded_instance.coordinates
    )

    print("Coordinate tuple restoration test passed.")


    # Test 8: Verify all customer demands.
    assert (
        loaded_instance.demands
        == instance.demands
    )

    print("Loaded demand verification passed.")


    # Test 9: Verify the vehicle capacity.
    assert (
        loaded_instance.capacity
        == instance.capacity
    )

    print("Loaded vehicle capacity test passed.")


    # Test 10: Verify the vehicle limit.
    assert (
        loaded_instance.vehicle_limit
        == instance.vehicle_limit
    )

    print("Loaded vehicle limit test passed.")


    # Test 11: Verify the complete distance matrix.
    assert (
        loaded_instance.distances
        == instance.distances
    )

    print("Loaded distance matrix test passed.")


    # Test 12: Verify the BKS value.
    assert loaded_instance.bks is None

    print("Loaded BKS test passed.")


    # Test 13: Verify complete object equality.
    assert loaded_instance == instance

    print("Complete save-load equality test passed.")


    # Test 14: Verify independent mutable storage.
    assert (
        loaded_instance.coordinates
        is not instance.coordinates
    )

    assert (
        loaded_instance.demands
        is not instance.demands
    )

    assert (
        loaded_instance.distances
        is not instance.distances
    )

    assert all(
        loaded_row is not original_row
        for loaded_row, original_row in zip(
            loaded_instance.distances,
            instance.distances
        )
    )

    print("Independent loaded storage test passed.")


    # Display file information.
    print("=" * 50)
    print("PERSISTENCE FILE STATISTICS")

    print("File name:", test_path.name)

    print(
        "File size (bytes):",
        test_path.stat().st_size
    )

    print(
        "File size (KB):",
        round(
            test_path.stat().st_size / 1024,
            2
        )
    )

    print(
        "Generated and loaded instances identical:",
        loaded_instance == instance
    )


# Test 15: Verify that temporary test data
# has been automatically removed.
assert not test_path.exists()

print("Temporary file cleanup test passed.")

print("=" * 50)
print("All instance persistence tests passed.")
