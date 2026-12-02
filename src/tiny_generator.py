
import random
import math

from src.instance import Instance

from src.medidrone_generator import (
    save_medidrone_instance,
    load_medidrone_instance
)



# ==========================================
# TINY INSTANCE CONFIGURATION
# ==========================================

# Team-specific random seed.
TEAM_SEED = 4686

# Required customer counts.
TINY_INSTANCE_SIZES = (7, 8, 9)

# Geographic area: 100 x 100.
AREA_SIZE = 100

# Depot at the center of the area.
DEPOT = (50.0, 50.0)

# Customer demand boundaries.
MIN_DEMAND = 1
MAX_DEMAND = 10

# Maximum capacity of each vehicle.
VEHICLE_CAPACITY = 20

def generate_tiny_coordinates(
    rng: random.Random,
    n: int
) -> list[tuple[float, float]]:

    # Start with the depot at index 0.
    coordinates = [DEPOT]

    # Generate n unique customer locations.
    while len(coordinates) < n + 1:

        # Generate random x and y coordinates.
        x = rng.uniform(0, AREA_SIZE)
        y = rng.uniform(0, AREA_SIZE)

        # Round coordinates to two decimal places.
        point = (round(x, 2), round(y, 2))

        # Prevent duplicate customer locations
        # and overlap with the depot.
        if point not in coordinates:
            coordinates.append(point)

    return coordinates

def generate_tiny_demands(
    rng: random.Random,
    n: int
) -> list[int]:

    # The depot has no customer demand.
    demands = [0]

    # Generate a random integer demand
    # for each customer.
    for _ in range(n):

        demand = rng.randint(
            MIN_DEMAND,
            MAX_DEMAND
        )

        demands.append(demand)

    return demands

def calculate_tiny_vehicle_limit(
    demands: list[int]
) -> int:

    # Exclude the depot and sort customer demands
    # in decreasing order.
    sorted_demands = sorted(
        demands[1:],
        reverse=True
    )

    # Store the current load of each vehicle.
    vehicle_loads: list[int] = []

    for demand in sorted_demands:

        # Check whether the individual demand
        # can fit into a vehicle.
        if demand > VEHICLE_CAPACITY:
            raise ValueError(
                "Customer demand exceeds vehicle capacity."
            )

        assigned = False

        # Search for the first vehicle with
        # sufficient remaining capacity.
        for index in range(len(vehicle_loads)):

            if (
                vehicle_loads[index] + demand
                <= VEHICLE_CAPACITY
            ):

                vehicle_loads[index] += demand

                assigned = True

                break

        # Create a new vehicle if the customer
        # cannot fit into any existing vehicle.
        if not assigned:
            vehicle_loads.append(demand)

    # Return the number of vehicles required
    # by the constructed feasible allocation.
    return len(vehicle_loads)

def build_tiny_distance_matrix(
    coordinates: list[tuple[float, float]]
) -> list[list[float]]:

    # Total number of nodes, including the depot.
    num_nodes = len(coordinates)

    # Initialize the distance matrix with zeros.
    distances = [
        [0.0 for _ in range(num_nodes)]
        for _ in range(num_nodes)
    ]

    # Calculate only the upper triangular part.
    for i in range(num_nodes):

        for j in range(i + 1, num_nodes):

            # Retrieve the coordinates of both nodes.
            x_i, y_i = coordinates[i]
            x_j, y_j = coordinates[j]

            # Calculate Euclidean distance.
            distance = math.sqrt(
                (x_i - x_j) ** 2
                + (y_i - y_j) ** 2
            )

            # Store the distance symmetrically.
            distances[i][j] = distance
            distances[j][i] = distance

    return distances

def generate_tiny_instance(
    n: int,
    base_seed: int = TEAM_SEED
) -> Instance:

    # Restrict generation to the required
    # tiny instance sizes.
    if n not in TINY_INSTANCE_SIZES:

        raise ValueError(
            "Tiny instance size must be 7, 8 or 9."
        )

    # Create a reproducible seed for each instance.
    seed = base_seed + n

    # Use one local random number generator.
    rng = random.Random(seed)

    # Generate customer coordinates.
    coordinates = generate_tiny_coordinates(
        rng, n
    )

    # Generate customer demands.
    demands = generate_tiny_demands(
        rng, n
    )

    # Determine a feasible vehicle limit.
    vehicle_limit = calculate_tiny_vehicle_limit(
        demands
    )

    # Construct the Euclidean distance matrix.
    distances = build_tiny_distance_matrix(
        coordinates
    )

    # Combine all generated information into
    # the shared Instance data structure.
    instance = Instance(
        name=f"Tiny-{n}-{seed}",
        n=n,
        coordinates=coordinates,
        demands=demands,
        capacity=VEHICLE_CAPACITY,
        vehicle_limit=vehicle_limit,
        distances=distances,
        bks=None
    )

    return instance

def save_tiny_instance(
    instance: Instance,
    filepath: str
) -> None:

    # Reuse the existing JSON serialization function.
    # Both generators use the same Instance structure.
    save_medidrone_instance(
        instance,
        filepath
    )

def load_tiny_instance(
    filepath: str
) -> Instance:

    # Reuse the existing JSON deserialization function.
    instance = load_medidrone_instance(
        filepath
    )

    return instance
