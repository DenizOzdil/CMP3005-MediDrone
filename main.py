
from src.instance import Instance
from src.solution import Solution


# Create a small CVRP instance to test our data structure.
instance = Instance(
    name="Test Instance",
    n=3,
    coordinates=[(0, 0), (3, 0), (0, 4), (3, 4)],
    demands=[0, 4, 6, 5],
    capacity=10,
    vehicle_limit=2,
    distances=[
        [0, 3, 4, 5],
        [3, 0, 5, 4],
        [4, 5, 0, 3],
        [5, 4, 3, 0]
    ]
)

# Create a manually prepared routing solution.
solution = Solution(
    routes=[[1, 2], [3]],
    route_loads=[10, 5],
    cost=22.0,
    feasible=True
)

# Display stored instance information.
print("Instance:", instance.name)
print("Customers:", instance.n)
print("Capacity:", instance.capacity)
print("Vehicle limit:", instance.vehicle_limit)

# Display stored solution information.
print("Routes:", solution.routes)
print("Route loads:", solution.route_loads)
print("Total cost:", solution.cost)
print("Feasible:", solution.feasible)
