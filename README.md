
# CMP3005-MediDrone

## Project Overview

CMP3005 Analysis of Algorithms Term Project.

This project investigates the Capacitated Vehicle
Routing Problem (CVRP) using three algorithms:

- Clarke-Wright Savings Algorithm
- Genetic Algorithm (GA)
- Tabu Search (TS)

## Repository Structure

- `src/`: Algorithm implementations and shared modules.
- `data/benchmarks/`: Benchmark CVRP instances.
- `data/medidrone/`: Team-specific MediDrone instance.
- `data/tiny/`: Small instances for exact optimization.
- `figures/`: Generated visualizations.
- `results/`: Experimental results.

## Development Environment

Tested environment:

- Python 3.15.2
- Matplotlib 3.11.2

Install visualization dependencies:

```bash
python -m pip install -r requirements.txt
```

## Benchmark Instances

| Instance | Customers | Capacity | Vehicle Limit | BKS |
|---|---:|---:|---:|---:|
| A-n32-k5 | 31 | 100 | 5 | 784 |
| A-n45-k6 | 44 | 100 | 6 | 944 |
| A-n60-k9 | 59 | 100 | 9 | 1354 |
| A-n80-k10 | 79 | 100 | 10 | 1763 |

## Team-Specific MediDrone Instance

| Parameter | Value |
|---|---|
| Instance name | MediDrone-4686 |
| Random seed | 4686 |
| Number of customers | 100 |
| Geographic area | 1000 x 1000 |
| Depot coordinates | (500, 500) |
| Number of clusters | 5 |
| Clustered customers | 80 |
| Uniform customers | 20 |
| Cluster standard deviation | 50 |
| European customers | 38 |
| Asian customers | 62 |
| Customer demand range | 1-30 |
| Total demand | 1705 |
| Vehicle capacity | 100 |
| Vehicle limit | 19 |
| Bosphorus crossing penalty | 150 |

### Distance Model

Transportation costs are calculated using Euclidean
distance plus a penalty of 150 whenever two locations
are on opposite sides of the Bosphorus.

Locations with x < 500 are classified as European.
Locations with x >= 500 are classified as Asian.

The depot is currently classified as Asian.
This boundary convention is an implementation
assumption pending assignment confirmation.

MediDrone distances are stored without integer rounding.

### Dataset Generation

Generate or verify the official dataset:

```bash
python generate_medidrone_data.py
```

The official dataset is stored at:

`data/medidrone/MediDrone-4686.json`

If the dataset already exists, its contents are
verified instead of being overwritten.

All algorithms should use the same official dataset.

### Visualization

Generate the customer distribution figure:

```bash
python visualize_medidrone.py
```

Output:

`figures/MediDrone-4686-distribution.png`

![MediDrone customer distribution](figures/MediDrone-4686-distribution.png)

## Testing

Run the following commands individually:

```bash
python test_parser.py
python test_validator.py
python test_clarke_wright.py
python test_fleet_repair.py
python test_cw_benchmarks.py
python test_cw_repaired_benchmarks.py
python test_medidrone_generator.py
python test_cw_medidrone.py
```

## Preliminary Clarke-Wright Results

| Instance | Classical CW | CW with Fleet Repair | Repaired Feasible |
|---|---:|---:|---|
| A-n32-k5 | 842 | 842 | Yes |
| A-n45-k6 | 997 | 982 | Yes |
| A-n60-k9 | 1408 | 1408 | Yes |
| A-n80-k10 | 1840 | 1840 | Yes |
| MediDrone-4686 | 17576.08 | 17576.08 | Yes |

Classical Clarke-Wright exceeds the vehicle limit
for A-n45-k6. The fleet repair extension successfully
produces a feasible solution.

### MediDrone Results

| Metric | Classical CW | CW with Fleet Repair |
|---|---:|---:|
| Transportation cost | 17576.08 | 17576.08 |
| Vehicles used | 18 | 18 |
| Customers served | 100 | 100 |
| Total demand served | 1705 | 1705 |
| Capacity utilization | 94.72% | 94.72% |
| Feasible | Yes | Yes |
| Fleet repair required | No | No |

Both MediDrone solutions passed independent
validation of customer coverage, route loads,
vehicle capacity, fleet size, transportation
cost and feasibility.

The optimal MediDrone transportation cost is unknown.

## Project Status

- Benchmark parser: Completed.
- Shared instance and solution structures: Completed.
- Shared solution validator: Completed.
- Clarke-Wright Savings: Completed.
- Fleet repair extension: Completed.
- MediDrone instance generation: Completed.
- MediDrone integration testing: Completed.
- Tiny instances and exact optimization: Pending.
- Genetic Algorithm: Team member responsibility.
- Tabu Search: Team member responsibility.
- Final complexity analysis: Pending completion.
- Final experimental evaluation: Pending completion.
