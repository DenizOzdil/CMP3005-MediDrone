
from dataclasses import dataclass


# Automatically generates the constructor for the class.
@dataclass
class Solution:

    # Stores the customer sequence of each drone's route.
    # The depot is implicitly included at both ends.
    routes: list[list[int]]

    # Stores the total demand carried by each drone.
    route_loads: list[int]

    # Total travel distance of all routes combined.
    cost: float

    # Indicates whether all CVRP constraints are satisfied.
    feasible: bool
