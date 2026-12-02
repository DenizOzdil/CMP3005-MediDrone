
import random

from pathlib import Path

import matplotlib.pyplot as plt

from src.medidrone_generator import (
    TEAM_SEED,
    AREA_SIZE,
    BOSPHORUS_X,
    CLUSTERED_CUSTOMERS,
    generate_cluster_centers,
    load_medidrone_instance
)


def main() -> None:

    # Determine the project root.
    project_root = Path(__file__).resolve().parent

    # Locate our official saved dataset.
    dataset_path = (
        project_root
        / "data"
        / "medidrone"
        / f"MediDrone-{TEAM_SEED}.json"
    )

    # Load the official instance.
    instance = load_medidrone_instance(
        str(dataset_path)
    )

    # Extract depot coordinates.
    depot_x, depot_y = instance.coordinates[0]

    # Extract clustered customer coordinates.
    clustered = instance.coordinates[
        1:CLUSTERED_CUSTOMERS + 1
    ]

    # Extract uniform customer coordinates.
    uniform = instance.coordinates[
        CLUSTERED_CUSTOMERS + 1:
    ]

    # Reproduce the original cluster centers.
    rng = random.Random(TEAM_SEED)
    centers = generate_cluster_centers(rng)

    # Create the figure.
    fig, ax = plt.subplots(figsize=(10, 10))

    # Shade the European region.
    ax.axvspan(
        0,
        BOSPHORUS_X,
        color="royalblue",
        alpha=0.05
    )

    # Shade the Asian region.
    ax.axvspan(
        BOSPHORUS_X,
        AREA_SIZE,
        color="seagreen",
        alpha=0.05
    )

    # Draw the Bosphorus boundary.
    ax.axvline(
        x=BOSPHORUS_X,
        color="deepskyblue",
        linestyle="--",
        linewidth=2,
        label="Bosphorus boundary"
    )

    # Plot the 80 clustered customers.
    ax.scatter(
        [point[0] for point in clustered],
        [point[1] for point in clustered],
        color="royalblue",
        s=40,
        alpha=0.8,
        label=f"Clustered customers ({len(clustered)})"
    )

    # Plot the 20 uniform customers.
    ax.scatter(
        [point[0] for point in uniform],
        [point[1] for point in uniform],
        color="darkorange",
        marker="^",
        s=60,
        label=f"Uniform customers ({len(uniform)})"
    )

    # Plot the five cluster centers.
    ax.scatter(
        [point[0] for point in centers],
        [point[1] for point in centers],
        color="black",
        marker="X",
        s=130,
        label="Cluster centers",
        zorder=5
    )

    # Label the cluster centers.
    for index, (x, y) in enumerate(centers):

        ax.annotate(
            f"C{index + 1}",
            (x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold"
        )

    # Plot the depot.
    ax.scatter(
        depot_x,
        depot_y,
        color="red",
        marker="s",
        s=180,
        edgecolors="black",
        label="Depot",
        zorder=6
    )

    # Label both geographical regions.
    ax.text(
        250, 970,
        "European Side",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )

    ax.text(
        750, 970,
        "Asian Side",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )

    # Configure map boundaries.
    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)

    # Preserve equal geographical scaling.
    ax.set_aspect("equal")

    # Configure axis labels and title.
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.set_title(
        f"{instance.name} - Customer Distribution\n"
        f"Customers: {instance.n} | "
        f"Capacity: {instance.capacity} | "
        f"Vehicle Limit: {instance.vehicle_limit}",
        fontsize=14,
        fontweight="bold"
    )

    # Configure the grid and legend.
    ax.grid(True, alpha=0.2)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2
    )

    fig.tight_layout()

    # Create the figures directory if necessary.
    figures_directory = project_root / "figures"

    figures_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define the output file path.
    output_path = (
        figures_directory
        / f"MediDrone-{TEAM_SEED}-distribution.png"
    )

    # Save the figure at high resolution.
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    # Display the visualization statistics.
    print("MediDrone visualization created.")
    print("Customers plotted:", instance.n)
    print("Clustered customers:", len(clustered))
    print("Uniform customers:", len(uniform))
    print("Cluster centers:", len(centers))
    print("Figure saved to:", output_path)

    # Display the figure.
    plt.show()

    # Release figure resources.
    plt.close(fig)


if __name__ == "__main__":
    main()
