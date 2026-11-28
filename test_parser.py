
from src.parser import parse_instance

# List of the four required benchmark files.
benchmark_files = [
    "data/benchmarks/A-n32-k5.vrp",
    "data/benchmarks/A-n45-k6.vrp",
    "data/benchmarks/A-n60-k9.vrp",
    "data/benchmarks/A-n80-k10.vrp"
]

# Read and test each benchmark individually.
for filepath in benchmark_files:

    # Construct an Instance object from the benchmark.
    instance = parse_instance(filepath)

    # Total number of vertices, including the depot.
    dimension = instance.n + 1

    # Display the instance information.
    print("=" * 50)
    print("Instance name:", instance.name)
    print("Number of customers:", instance.n)
    print("Vehicle capacity:", instance.capacity)
    print("Vehicle limit:", instance.vehicle_limit)
    print("Best-known solution:", instance.bks)
    print("Total demand:", sum(instance.demands))

    # Check coordinate and demand list lengths.
    assert len(instance.coordinates) == dimension
    assert len(instance.demands) == dimension

    # Check that the depot has zero demand.
    assert instance.demands[0] == 0

    # Check the number of distance matrix rows.
    assert len(instance.distances) == dimension

    # Check every element of the distance matrix.
    for i in range(dimension):

        # Check the number of columns.
        assert len(instance.distances[i]) == dimension

        # Check diagonal elements.
        assert instance.distances[i][i] == 0

        for j in range(dimension):

            # Check that the matrix is symmetric.
            assert instance.distances[i][j] == instance.distances[j][i]

            # Check that distances are non-negative.
            assert instance.distances[i][j] >= 0

    # Necessary capacity conditions for feasibility.
    assert max(instance.demands) <= instance.capacity
    assert sum(instance.demands) <= (
        instance.capacity * instance.vehicle_limit
    )

    print("All structural checks passed.")

print("=" * 50)
print("All four benchmarks passed the structural tests.")
