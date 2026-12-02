import random
import math
import json

from pathlib import Path
from dataclasses import asdict

from src.instance import Instance


# Team-specific random seed.
TEAM_SEED = 4686

# Total number of customers, excluding the depot.
NUM_CUSTOMERS = 100

# Standard deviation of clustered customer coordinates.
CLUSTER_STD_DEV = 50.0

# Coordinate limits of the geographical area.
AREA_SIZE = 1000

# Depot coordinates.
DEPOT = (500.0, 500.0)

# Number of customer clusters.
NUM_CLUSTERS = 5

# Number of clustered and uniform customers.
CLUSTERED_CUSTOMERS = 80
UNIFORM_CUSTOMERS = 20

# Customer demand limits.
MIN_DEMAND = 1
MAX_DEMAND = 30

# Maximum drone payload capacity.
VEHICLE_CAPACITY = 100

# Bosphorus boundary.
BOSPHORUS_X = 500

# Additional cost of crossing the Bosphorus.
CROSSING_PENALTY = 150

def generate_cluster_centers(
    rng: random.Random
) -> list[tuple[float, float]]:

    # Store all generated cluster centers.
    centers = []

    # Generate cluster centers on the European side.
    for _ in range(NUM_CLUSTERS // 2):

        x = rng.uniform(100, 400)
        y = rng.uniform(100, 900)

        centers.append((x, y))

    # Generate the remaining centers on the Asian side.
    for _ in range(NUM_CLUSTERS - NUM_CLUSTERS // 2):

        x = rng.uniform(600, 900)
        y = rng.uniform(100, 900)

        centers.append((x, y))

    return centers

def generate_clustered_customers(
    rng: random.Random,
    centers: list[tuple[float, float]]
) -> list[tuple[float, float]]:

    # Store the generated customer coordinates.
    customers = []

    # Calculate the number of customers per cluster.
    customers_per_cluster = (
        CLUSTERED_CUSTOMERS // len(centers)
    )

    # Calculate any remaining customers.
    remainder = CLUSTERED_CUSTOMERS % len(centers)

    # Generate customers around each cluster center.
    for index, (center_x, center_y) in enumerate(centers):

        # Distribute remaining customers among
        # the first few clusters if necessary.
        cluster_size = customers_per_cluster

        if index < remainder:
            cluster_size += 1

        # Generate the customers belonging to this cluster.
        for _ in range(cluster_size):

            while True:

                # Generate Gaussian-distributed coordinates.
                x = rng.gauss(
                    center_x,
                    CLUSTER_STD_DEV
                )

                y = rng.gauss(
                    center_y,
                    CLUSTER_STD_DEV
                )

                # Reject coordinates outside the map.
                if not (
                    0 <= x <= AREA_SIZE
                    and 0 <= y <= AREA_SIZE
                ):
                    continue

                # Keep European customers on the European side.
                if center_x < BOSPHORUS_X:
                    if x >= BOSPHORUS_X:
                        continue

                # Keep Asian customers on the Asian side.
                else:
                    if x < BOSPHORUS_X:
                        continue

                # Store the valid customer coordinates.
                customers.append((x, y))

                # Finish generating this customer.
                break

    return customers

def generate_uniform_customers(
    rng: random.Random
) -> list[tuple[float, float]]:

    # Store uniformly distributed customer coordinates.
    customers = []

    # Generate the required number of uniform customers.
    for _ in range(UNIFORM_CUSTOMERS):

        # Generate coordinates across the entire map.
        x = rng.uniform(0, AREA_SIZE)
        y = rng.uniform(0, AREA_SIZE)

        # Store the generated customer coordinates.
        customers.append((x, y))

    return customers

def generate_customer_demands(
    rng: random.Random
) -> list[int]:

    # Initialize the demand list with the depot.
    # The depot has zero demand.
    demands = [0]

    # Generate a random demand for every customer.
    for _ in range(NUM_CUSTOMERS):

        # Generate a uniformly distributed integer
        # between the minimum and maximum demand.
        demand = rng.randint(
            MIN_DEMAND,
            MAX_DEMAND
        )

        # Append the demand to the list.
        demands.append(demand)

    return demands

def calculate_vehicle_limit(
    demands: list[int]
) -> int:

    # Calculate the total demand of all customers.
    # Including the depot does not affect the sum
    # because its demand is zero.
    total_demand = sum(demands)

    # Calculate the capacity-based lower bound
    # on the number of vehicles.
    minimum_vehicles = math.ceil(
        total_demand / VEHICLE_CAPACITY
    )

    # Add one extra vehicle according to
    # the MediDrone project requirements.
    vehicle_limit = minimum_vehicles + 1

    return vehicle_limit

def get_side(
    coordinate: tuple[float, float]
) -> str:

    # Extract the x coordinate.
    x = coordinate[0]

    # Classify the location according to
    # the Bosphorus boundary.
    if x < BOSPHORUS_X:
        return "European"

    return "Asian"

def calculate_euclidean_distance(
    point_a: tuple[float, float],
    point_b: tuple[float, float]
) -> float:

    # Calculate the horizontal difference.
    dx = point_a[0] - point_b[0]

    # Calculate the vertical difference.
    dy = point_a[1] - point_b[1]

    # Apply the Euclidean distance formula.
    distance = math.sqrt(dx ** 2 + dy ** 2)

    return distance

def calculate_medidrone_distance(
    point_a: tuple[float, float],
    point_b: tuple[float, float]
) -> float:

    # Calculate the original Euclidean distance.
    distance = calculate_euclidean_distance(
        point_a,
        point_b
    )

    # Determine which side each location belongs to.
    side_a = get_side(point_a)
    side_b = get_side(point_b)

    # Apply the additional penalty when
    # the locations are on different sides.
    if side_a != side_b:
        distance += CROSSING_PENALTY

    return distance

def build_distance_matrix(
    coordinates: list[tuple[float, float]]
) -> list[list[float]]:

    # Determine the total number of locations,
    # including the depot.
    num_locations = len(coordinates)

    # Initialize an N x N matrix with zeros.
    distances = [
        [0.0] * num_locations
        for _ in range(num_locations)
    ]

    # Calculate only the upper triangular part.
    for i in range(num_locations):

        for j in range(i + 1, num_locations):

            # Calculate the Bosphorus-penalized
            # distance between locations i and j.
            distance = calculate_medidrone_distance(
                coordinates[i],
                coordinates[j]
            )

            # Store the calculated distance.
            distances[i][j] = distance

            # Copy the value to the symmetric position.
            distances[j][i] = distance

    return distances

def generate_medidrone_instance(
    seed: int = TEAM_SEED
) -> Instance:

    # Initialize a dedicated random generator.
    # Using the same seed produces the same instance.
    rng = random.Random(seed)

    # Step 1: Generate the cluster centers.
    centers = generate_cluster_centers(rng)

    # Step 2: Generate the clustered customers.
    clustered_customers = generate_clustered_customers(
        rng,
        centers
    )

    # Step 3: Generate the uniform customers.
    uniform_customers = generate_uniform_customers(
        rng
    )

    # Step 4: Combine the depot and all customers.
    # The depot must always have index 0.
    coordinates = (
        [DEPOT]
        + clustered_customers
        + uniform_customers
    )

    # Step 5: Generate the customer demands.
    demands = generate_customer_demands(rng)

    # Step 6: Calculate the maximum vehicle count.
    vehicle_limit = calculate_vehicle_limit(
        demands
    )

    # Step 7: Construct the complete distance matrix.
    distances = build_distance_matrix(
        coordinates
    )

    # Step 8: Construct the shared Instance object.
    instance = Instance(
        name=f"MediDrone-{seed}",
        n=NUM_CUSTOMERS,
        coordinates=coordinates,
        demands=demands,
        capacity=VEHICLE_CAPACITY,
        vehicle_limit=vehicle_limit,
        distances=distances,
        bks=None
    )

    return instance

def save_medidrone_instance(
    instance: Instance,
    filepath: str
) -> None:

    # Convert the provided file path
    # into a Path object.
    path = Path(filepath)

    # Create the destination directory if
    # it does not already exist.
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert the Instance dataclass
    # into a dictionary.
    instance_data = asdict(instance)

    # Open the destination file in write mode.
    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        # Save the instance in JSON format.
        json.dump(
            instance_data,
            file,
            indent=4,
            allow_nan=False
        )

def load_medidrone_instance(
    filepath: str
) -> Instance:

    # Convert the file path into a Path object.
    path = Path(filepath)

    # Open and read the JSON file.
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        instance_data = json.load(file)

    # JSON represents coordinates as lists.
    # Convert them back into tuples to match
    # our shared Instance data structure.
    coordinates = [
        (coordinate[0], coordinate[1])
        for coordinate in instance_data["coordinates"]
    ]

    # Reconstruct the original Instance object.
    instance = Instance(
        name=instance_data["name"],
        n=instance_data["n"],
        coordinates=coordinates,
        demands=instance_data["demands"],
        capacity=instance_data["capacity"],
        vehicle_limit=instance_data["vehicle_limit"],
        distances=instance_data["distances"],
        bks=instance_data["bks"]
    )

    return instance
