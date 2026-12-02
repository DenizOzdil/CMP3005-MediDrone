
from pathlib import Path

from src.medidrone_generator import (
    TEAM_SEED,
    generate_medidrone_instance,
    save_medidrone_instance,
    load_medidrone_instance
)


def main() -> None:

    # Determine the project root directory.
    project_root = Path(__file__).resolve().parent

    # Define the official dataset file path.
    filepath = (
        project_root
        / "data"
        / "medidrone"
        / f"MediDrone-{TEAM_SEED}.json"
    )

    # Generate our official team-specific instance.
    instance = generate_medidrone_instance(
        TEAM_SEED
    )

    # Avoid accidentally overwriting the official dataset.
    if filepath.exists():

        print("Official dataset already exists.")
        print("Verifying existing dataset...")

    else:

        # Save the generated instance permanently.
        save_medidrone_instance(
            instance,
            str(filepath)
        )

        print("Official MediDrone dataset created.")

    # Load the saved instance for verification.
    loaded_instance = load_medidrone_instance(
        str(filepath)
    )

    # Verify that the saved dataset matches
    # the generated instance exactly.
    assert loaded_instance == instance, (
        "Saved dataset differs from the generated instance."
    )

    # Display the final dataset statistics.
    print("=" * 50)
    print("OFFICIAL MEDIDRONE DATASET")
    print("=" * 50)

    print("Instance name:", instance.name)
    print("Team seed:", TEAM_SEED)
    print("Customers:", instance.n)
    print("Depot:", instance.coordinates[0])
    print("Total demand:", sum(instance.demands))
    print("Vehicle capacity:", instance.capacity)
    print("Vehicle limit:", instance.vehicle_limit)

    print(
        "Distance matrix:",
        len(instance.distances),
        "x",
        len(instance.distances[0])
    )

    print("Best-known solution:", instance.bks)
    print("File path:", filepath)

    print(
        "File size (bytes):",
        filepath.stat().st_size
    )

    print(
        "Dataset verification:",
        loaded_instance == instance
    )

    print("=" * 50)
    print("Official MediDrone dataset is ready.")


if __name__ == "__main__":
    main()
