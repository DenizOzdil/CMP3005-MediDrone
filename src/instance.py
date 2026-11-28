from dataclasses import dataclass


# Automatically generates the constructor for the class.
@dataclass
class Instance:

    # Name of the CVRP problem instance.
    name: str

    # Number of customers, excluding the depot.
    n: int

    # Stores the (x, y) coordinates of every vertex.
    # Index 0 represents the depot.
    coordinates: list[tuple[float, float]]

    # Stores the demand of each customer.
    # The demand of the depot is always 0.
    demands: list[int]

    # Maximum payload capacity of a single drone (Q).
    capacity: int

    # Maximum number of drones available (K).
    vehicle_limit: int

    # Precomputed distance matrix of size (n+1) x (n+1).
    # distances[i][j] gives the distance from vertex i to j.
    # Allows O(1) distance retrieval during algorithms.
    distances: list[list[float]]

    # Best-known solution cost for benchmark comparison.
    # None if no reference solution is available.
    bks: float | None = None