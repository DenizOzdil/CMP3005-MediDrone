
import math
import re

from src.instance import Instance

def parse_instance(filepath: str) -> Instance:
    # Stores general information about the benchmark.
    metadata = {}

    # Stores vertex IDs and their coordinates.
    coordinates = {}

    # Stores vertex IDs and customer demands.
    demands = {}

    # Stores the original depot identifier.
    depot = None

    # Indicates which section of the file is being read.
    section = "HEADER"

    # Open the benchmark file in read-only mode.
    with open(filepath, "r", encoding="utf-8") as file:

        # Read the file one line at a time.
        for line in file:

            # Remove unnecessary spaces and newline characters.
            line = line.strip()

            # Ignore empty lines.
            if not line:
                continue

            # Stop reading when the end of the file is reached.
            if line == "EOF":
                break

            # Detect the beginning of a new data section.
            if line in (
                "NODE_COORD_SECTION",
                "DEMAND_SECTION",
                "DEPOT_SECTION"
            ):
                section = line
                continue

            # Extract key-value pairs from the header.
            if section == "HEADER":

                # Split only at the first colon.
                if ":" in line:
                    key, value = line.split(":", 1)
                    metadata[key.strip()] = value.strip()

            # Extract vertex IDs and their coordinates.
            elif section == "NODE_COORD_SECTION":

                # Separate the three values using whitespace.
                parts = line.split()

                # Convert strings into numerical values.
                vertex_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])

                # Store coordinates using the vertex ID.
                coordinates[vertex_id] = (x, y)

            # Extract the demand of each vertex.
            elif section == "DEMAND_SECTION":

                # Separate the vertex ID and demand.
                parts = line.split()

                # Convert both values into integers.
                vertex_id = int(parts[0])
                demand = int(parts[1])

                # Store the demand using the vertex ID.
                demands[vertex_id] = demand

            # Identify the original depot vertex.
            elif section == "DEPOT_SECTION":

                # Convert the line into an integer.
                depot_id = int(line)

                # -1 indicates the end of the depot section.
                if depot_id == -1:
                    continue

                # Store the original depot identifier.
                depot = depot_id


   
    # Ensure that a valid depot was identified.
    if depot is None:
        raise ValueError("No depot found in the benchmark file.")

    # Ensure that coordinates and demands belong to the same vertices.
    if coordinates.keys() != demands.keys():
        raise ValueError("Coordinate and demand IDs do not match.")

    # Ensure that the depot exists in the extracted data.
    if depot not in coordinates:
        raise ValueError("Invalid depot identifier.")

    # Place the depot first so that its internal index becomes 0.
    ordered_ids = [depot]

    # Add all remaining vertex IDs in ascending order.
    for vertex_id in sorted(coordinates.keys()):
        if vertex_id != depot:
            ordered_ids.append(vertex_id)

    # Create lists compatible with the Instance class.
    coordinate_list = []
    demand_list = []

    # Convert the dictionaries into ordered lists.
    for vertex_id in ordered_ids:
        coordinate_list.append(coordinates[vertex_id])
        demand_list.append(demands[vertex_id])

    # Temporarily display the remapped information.
    
    # Extract the benchmark name.
    name = metadata["NAME"]

    # Convert dimension and capacity into integers.
    dimension = int(metadata["DIMENSION"])
    capacity = int(metadata["CAPACITY"])

    # Calculate the number of customers, excluding the depot.
    n = dimension - 1

    # Verify that the declared dimension matches the extracted data.
    if dimension != len(coordinate_list):
        raise ValueError("Dimension does not match vertex count.")

    # Retrieve the benchmark comment.
    comment = metadata.get("COMMENT", "")

    # Search for the number of vehicles in the comment.
    vehicle_match = re.search(r"No of trucks:\s*(\d+)", comment)

    # Ensure that the vehicle limit was found.
    if vehicle_match is None:
        raise ValueError("Vehicle limit not found.")

    # Extract the vehicle limit and convert it into an integer.
    vehicle_limit = int(vehicle_match.group(1))

    # Search for the best-known solution value.
    bks_match = re.search(r"Optimal value:\s*(\d+)", comment)

    # Extract the best-known solution if available.
    bks = None

    if bks_match is not None:
        bks = float(bks_match.group(1))


    # Ensure that the benchmark uses Euclidean distances.
    if metadata.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError("Unsupported edge weight type.")

    # Initialize a square distance matrix with zeros.
    distances = [
        [0.0 for j in range(dimension)]
        for i in range(dimension)
    ]

    # Calculate the distance between each pair of vertices.
    for i in range(dimension):

        # Retrieve the coordinates of the first vertex.
        x_i, y_i = coordinate_list[i]

        for j in range(i + 1, dimension):

            # Retrieve the coordinates of the second vertex.
            x_j, y_j = coordinate_list[j]

            # Calculate the Euclidean distance.
            distance = math.sqrt(
                (x_i - x_j) ** 2 +
                (y_i - y_j) ** 2
            )

            # Apply the benchmark's rounding convention.
            distance = float(math.floor(distance + 0.5))

            # Store the distance in both directions.
            distances[i][j] = distance
            distances[j][i] = distance


    # Construct an Instance object using the processed benchmark data.
    instance = Instance(
        name=name,
        n=n,
        coordinates=coordinate_list,
        demands=demand_list,
        capacity=capacity,
        vehicle_limit=vehicle_limit,
        distances=distances,
        bks=bks
    )

    # Return the completed instance to the caller.
    return instance
