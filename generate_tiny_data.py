
from pathlib import Path

from src.tiny_generator import (
    TEAM_SEED,
    TINY_INSTANCE_SIZES,
    generate_tiny_instance,
    save_tiny_instance,
    load_tiny_instance
)


def main() -> None:

    # Determine the project root directory.
    project_root = Path(__file__).resolve().parent

    # Define the permanent dataset directory.
    output_directory = (
        project_root / "data" / "tiny"
    )

    # Create the directory if it does not exist.
    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("OFFICIAL TINY INSTANCE GENERATION")
    print("=" * 60)

    print("Team seed:", TEAM_SEED)

    created_count = 0
    verified_count = 0

    # Generate all three required instances.
    for n in TINY_INSTANCE_SIZES:

        instance = generate_tiny_instance(n)

        filepath = (
            output_directory
            / f"{instance.name}.json"
        )

        print("-" * 60)
        print("Instance:", instance.name)

        # Protect existing official datasets
        # from accidental overwriting.
        if filepath.exists():

            existing_instance = load_tiny_instance(
                str(filepath)
            )

            if existing_instance != instance:

                raise ValueError(
                    f"Existing dataset differs from "
                    f"generated instance: {filepath}"
                )

            verified_count += 1

            print(
                "Existing dataset verified."
            )

        else:

            save_tiny_instance(
                instance,
                str(filepath)
            )

            created_count += 1

            print(
                "New dataset successfully created."
            )

        # Reload the permanent dataset.
        loaded_instance = load_tiny_instance(
            str(filepath)
        )

        # Verify complete instance equality.
        assert loaded_instance == instance

        print("Customers:", loaded_instance.n)

        print(
            "Random seed:",
            TEAM_SEED + n
        )

        print(
            "Total demand:",
            sum(loaded_instance.demands)
        )

        print(
            "Vehicle capacity:",
            loaded_instance.capacity
        )

        print(
            "Vehicle limit:",
            loaded_instance.vehicle_limit
        )

        print(
            "Distance matrix:",
            f"{n + 1} x {n + 1}"
        )

        print(
            "BKS:",
            loaded_instance.bks
        )

        print(
            "File size:",
            filepath.stat().st_size,
            "bytes"
        )

        print(
            "Save/load equality:",
            loaded_instance == instance
        )

        print("Saved file:", filepath)

    # Display the final generation summary.
    print("=" * 60)
    print("TINY DATASET GENERATION SUMMARY")
    print("=" * 60)

    print(
        "New datasets created:",
        created_count
    )

    print(
        "Existing datasets verified:",
        verified_count
    )

    print(
        "Total datasets:",
        created_count + verified_count
    )

    assert (
        created_count + verified_count
        == len(TINY_INSTANCE_SIZES)
    )

    print("=" * 60)
    print("All official tiny datasets are ready.")


if __name__ == "__main__":
    main()
