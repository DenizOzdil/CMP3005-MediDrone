
# CMP3005-MediDrone

## Project Overview

CMP3005 Analysis of Algorithms Term Project.

This project investigates the Capacitated Vehicle Routing
Problem (CVRP) using three algorithms:

- Clarke-Wright Savings Algorithm
- Genetic Algorithm (GA)
- Tabu Search (TS)

An additional exact dynamic programming solver is implemented
to establish ground-truth optimal solutions for tiny instances.

The classical Clarke-Wright algorithm is also extended with
a fleet repair mechanism to address vehicle limit violations.

## Repository Structure

- `src/`: Algorithm implementations and shared modules.
- `data/benchmarks/`: Benchmark CVRP instances.
- `data/medidrone/`: Team-specific MediDrone instance.
- `data/tiny/`: Small instances for exact optimization.
- `figures/`: Generated visualizations.
- `results/`: Experimental results and ground-truth solutions.

### Shared Modules

| File | Purpose |
|---|---|
| `src/instance.py` | Shared CVRP instance data structure |
| `src/solution.py` | Shared solution data structure |
| `src/parser.py` | Benchmark instance parser |
| `src/validator.py` | Solution evaluation and feasibility validation |
| `src/clarke_wright.py` | Classical and repaired Clarke-Wright |
| `src/fleet_repair.py` | Fleet limit repair mechanisms |
| `src/medidrone_generator.py` | MediDrone instance generation |
| `src/tiny_generator.py` | Tiny instance generation |
| `src/exact_solver.py` | Exact CVRP optimization |

## Development Environment

Tested environment:

- Python 3.15.2
- Matplotlib 3.11.2

Install visualization dependencies:

```bash
python -m pip install -r requirements.txt
```

The implemented optimization algorithms use Python's
standard library and do not require external optimization
solver packages.

## Benchmark Instances

| Instance | Customers | Capacity | Vehicle Limit | BKS |
|---|---:|---:|---:|---:|
| A-n32-k5 | 31 | 100 | 5 | 784 |
| A-n45-k6 | 44 | 100 | 6 | 944 |
| A-n60-k9 | 59 | 100 | 9 | 1354 |
| A-n80-k10 | 79 | 100 | 10 | 1763 |

The customer counts exclude the depot.

Benchmark transportation costs are calculated using
the rounded EUC_2D distance convention.

BKS denotes the best-known solution cost.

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

The Bosphorus is represented by the vertical boundary
x = 500.

- Locations with x < 500 are classified as European.
- Locations with x >= 500 are classified as Asian.

The depot is located at (500, 500) and is therefore
classified as Asian according to the assignment
specification.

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

## Tiny Instances and Exact Optimization

Three reproducible tiny CVRP instances were generated
to establish ground-truth optimal solutions for
evaluating heuristic and metaheuristic algorithms.

### Generation Parameters

| Parameter | Value |
|---|---|
| Team seed | 4686 |
| Instance seed | Team seed + customer count |
| Customer counts | 7, 8 and 9 |
| Coordinate area | 100 x 100 |
| Depot location | (50, 50) |
| Customer demand range | 1-10 |
| Demand distribution | Uniform integers |
| Vehicle capacity | 20 |
| Vehicle limit calculation | First-Fit Decreasing |
| Distance metric | Unrounded Euclidean |
| Bosphorus crossing penalty | Not applied |

The vehicle limits determined using First-Fit
Decreasing coincide with the capacity-based
theoretical lower bounds for these three instances.

### Official Tiny Instances

| Instance | Customers | Seed | Total Demand | Capacity | Vehicle Limit |
|---|---:|---:|---:|---:|---:|
| Tiny-7-4693 | 7 | 4693 | 39 | 20 | 2 |
| Tiny-8-4694 | 8 | 4694 | 42 | 20 | 3 |
| Tiny-9-4695 | 9 | 4695 | 35 | 20 | 2 |

The permanent datasets are stored at:

- `data/tiny/Tiny-7-4693.json`
- `data/tiny/Tiny-8-4694.json`
- `data/tiny/Tiny-9-4695.json`

Generate or verify the official datasets:

```bash
python generate_tiny_data.py
```

Existing datasets are verified rather than overwritten.

### Exact CVRP Solver

The exact solver is implemented in:

`src/exact_solver.py`

The algorithm combines two dynamic programming approaches:

1. Held-Karp dynamic programming determines the optimal
   depot-to-depot route for every capacity-feasible
   customer subset.

2. Fleet-constrained partition dynamic programming
   determines the optimal combination of customer
   subsets while respecting the maximum number of
   available vehicles.

Bitmask representations are used to identify
customer subsets.

Parent tables allow reconstruction of optimal
customer allocations and visiting sequences.

The solver examines every permitted fleet size
rather than requiring exactly K vehicles.

The solver supports instances containing at most
nine customers to prevent accidental exponential
computation on large instances.

### Exact Solver Interface

```python
from src.exact_solver import solve_exact_cvrp

solution = solve_exact_cvrp(instance)

print(solution.routes)
print(solution.route_loads)
print(solution.cost)
print(solution.feasible)
```

Routes are represented without explicit depot nodes.
The depot is implicitly added at the beginning and
end of every route.

The solver returns an infeasible Solution object
with infinite cost when no feasible solution exists.

### Verified Global Optima

| Instance | Optimal Cost | Vehicles Used |
|---|---:|---:|
| Tiny-7-4693 | 370.77671341 | 2 |
| Tiny-8-4694 | 322.07933769 | 3 |
| Tiny-9-4695 | 295.88748915 | 2 |

### Optimal Routes

#### Tiny-7-4693

| Vehicle | Route Including Depot | Load |
|---|---|---:|
| 1 | 0 - 6 - 5 - 1 - 4 - 0 | 19 |
| 2 | 0 - 7 - 3 - 2 - 0 | 20 |

Total optimal cost: 370.77671341

#### Tiny-8-4694

| Vehicle | Route Including Depot | Load |
|---|---|---:|
| 1 | 0 - 1 - 6 - 8 - 7 - 0 | 20 |
| 2 | 0 - 4 - 2 - 3 - 0 | 13 |
| 3 | 0 - 5 - 0 | 9 |

Total optimal cost: 322.07933769

#### Tiny-9-4695

| Vehicle | Route Including Depot | Load |
|---|---|---:|
| 1 | 0 - 7 - 4 - 2 - 1 - 6 - 3 - 0 | 20 |
| 2 | 0 - 9 - 5 - 8 - 0 | 15 |

Total optimal cost: 295.88748915

### Independent Optimality Verification

The exact dynamic programming solver was independently
verified using exhaustive customer permutation and
capacity-feasible split enumeration.

| Instance | Feasible Non-Empty Subsets | Optimal DP States | Route Permutations |
|---|---:|---:|---:|
| Tiny-7 | 69 | 183 | 493 |
| Tiny-8 | 122 | 368 | 1876 |
| Tiny-9 | 336 | 1299 | 34149 |
| Total | 527 | 1850 | 36518 |

Complete CVRP optimality verification:

| Instance | Customer Permutations | Feasible Representations |
|---|---:|---:|
| Tiny-7 | 5040 | 1728 |
| Tiny-8 | 40320 | 236736 |
| Tiny-9 | 362880 | 527040 |
| Total | 408240 | 765504 |

Feasible representation counts may include equivalent
solutions caused by route reversal or vehicle ordering.

Both exact optimization methods agreed within
floating-point numerical tolerance for all three
official tiny instances.

The brute-force reference solver is implemented in
`test_exact_solver.py` and is used exclusively for
correctness verification.

## Clarke-Wright Savings Algorithm

The classical Clarke-Wright algorithm constructs
an initial singleton route for every customer.

Customer-pair savings are calculated and sorted
in descending order.

Compatible routes are merged when:

- The customers belong to different routes.
- Both selected customers are route endpoints.
- The combined route satisfies vehicle capacity.
- The corresponding savings value is positive.

The resulting solution is evaluated using the
shared solution validator.

### Fleet Repair Extension

Classical Clarke-Wright does not guarantee that
the final number of routes satisfies the fleet limit.

The additional fleet repair mechanism attempts
to eliminate excess routes using customer relocation.

The repair implementation includes:

- Cheapest feasible insertion.
- Direct route elimination.
- Preparatory relocation followed by route elimination.

Already-feasible solutions are preserved without
modification.

The repair mechanism is heuristic and does not guarantee
that every feasible CVRP instance can be repaired
successfully.

Classical Clarke-Wright and repaired Clarke-Wright
are reported separately in experimental comparisons.

## Preliminary Clarke-Wright Results

### Benchmark and MediDrone Results

| Instance | Classical CW | CW with Fleet Repair | Repaired Feasible |
|---|---:|---:|---|
| A-n32-k5 | 842 | 842 | Yes |
| A-n45-k6 | 997 | 982 | Yes |
| A-n60-k9 | 1408 | 1408 | Yes |
| A-n80-k10 | 1840 | 1840 | Yes |
| MediDrone-4686 | 17576.08 | 17576.08 | Yes |

Classical Clarke-Wright exceeds the vehicle limit
for A-n45-k6.

The fleet repair extension successfully produces
a feasible solution using six vehicles.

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

The theoretical minimum vehicle count is 18.

Both algorithms achieve this minimum vehicle count,
but this does not establish transportation cost
optimality.

The optimal MediDrone transportation cost is unknown.

### Tiny Instance Comparison

| Instance | Exact DP | Classical CW | Repaired CW |
|---|---:|---:|---:|
| Tiny-7 | 370.776713 | 384.901181 (Infeasible) | 376.112232 |
| Tiny-8 | 322.079338 | 322.079338 | 322.079338 |
| Tiny-9 | 295.887489 | 303.717883 | 303.717883 |

### Tiny Instance Optimality Gaps

| Instance | Classical CW | Repaired CW |
|---|---:|---:|
| Tiny-7 | N/A | 1.439011% |
| Tiny-8 | 0.000000% | 0.000000% |
| Tiny-9 | 2.646409% | 2.646409% |

### Tiny Instance Summary

| Metric | Classical CW | Repaired CW |
|---|---:|---:|
| Feasible instances | 2/3 | 3/3 |
| Globally optimal solutions | 1/3 | 1/3 |
| Mean feasible optimality gap | 1.323205% | 1.361807% |

The fleet repair extension successfully resolves
the vehicle limit violation for Tiny-7.

Both Clarke-Wright implementations reach the
global optimum for Tiny-8.

The mean feasible gaps are calculated over different
sets of instances because classical Clarke-Wright
is infeasible for Tiny-7.

Therefore, their mean gaps are not directly comparable.

On instances where both algorithms are feasible,
their solution costs are identical.

### Exact Solver Runtime Comparison

| Instance | Dynamic Programming | Brute Force | Measured Speedup |
|---|---:|---:|---:|
| Tiny-7 | 0.413 ms | 10.732 ms | 25.97x |
| Tiny-8 | 1.315 ms | 267.387 ms | 203.34x |
| Tiny-9 | 2.940 ms | 1388.456 ms | 472.22x |

These values represent preliminary single-run measurements.

They are not formal repeated performance benchmarks
and may vary depending on hardware and system load.

## Computational Complexity

Let:

- n denote the number of customers.
- K denote the maximum number of available vehicles.

### Classical Clarke-Wright

The number of customer-pair savings is O(n^2).

Sorting the savings requires O(n^2 log n) time.

Route tracking supports efficient endpoint and
route membership checks.

The total worst-case time complexity is:

    O(n^2 log n)

The overall space complexity is:

    O(n^2)

The distance matrix and savings list dominate
the space requirements.

These bounds refer to classical Clarke-Wright.
The fleet repair extension has additional
computational costs.

### Instance Generation

The expected MediDrone instance generation time
is dominated by distance matrix construction.

Expected time complexity:

    O(n^2)

Space complexity:

    O(n^2)

Cluster coordinate generation uses rejection
sampling, which has no fixed deterministic
worst-case iteration bound.

### Exact CVRP Solver

The effective fleet limit is capped at min(K, n).

| Component | Time Complexity | Space Complexity |
|---|---|---|
| Subset demand calculation | O(2^n) | O(2^n) |
| Capacity feasibility identification | O(2^n) | O(2^n) |
| Held-Karp DP | O(n^2 * 2^n) | O((n+1) * 2^n) |
| Complete route cost calculation | O(n * 2^n) | O(2^n) |
| Fleet partition DP | O(K * 3^n) | O((K+1) * 2^n) |
| Partition reconstruction | O(K) | O(K) |
| Combined route reconstruction | O(n) | O(n) |

The overall exact solver time complexity for
non-empty instances is:

    O(n^2 * 2^n + K * 3^n)

The overall exact solver space complexity is:

    O((n + K + 1) * 2^n)

The complexity bounds assume constant-time operations
on the small bitmasks used by the solver.

The fleet partition algorithm uses an anchor-bit
restriction to avoid redundant partitions caused
by interchangeable vehicles.

Capacity pruning and partition symmetry reduction
reduce computational workload without changing
the general asymptotic upper bounds.

The exponential complexity makes the exact approach
suitable for tiny ground-truth instances rather
than large-scale CVRP problems.

## Results and Ground Truth

The official tiny instance results are stored in:

- `results/tiny_optimal_solutions.json`
- `results/tiny_algorithm_comparison.csv`

The JSON file contains:

- Instance metadata.
- Full-precision optimal costs.
- Optimal routes.
- Vehicle loads.
- Feasibility status.
- Independent verification method.

The CSV file contains:

- Instance name and customer count.
- Instance seed.
- Algorithm name.
- Vehicle capacity and fleet limit.
- Vehicles used.
- Feasibility status.
- Transportation cost.
- Exact optimal cost.
- Optimality gap.
- Preliminary execution time.

Generate or regenerate the result files:

```bash
python export_tiny_results.py
```

The export script regenerates the result files with
fresh execution time measurements without modifying
the original instance datasets.

### Accessing Ground-Truth Optimal Costs

```python
import json

from pathlib import Path

reference_path = (
    Path("results") / "tiny_optimal_solutions.json"
)

with open(reference_path, encoding="utf-8") as file:
    references = json.load(file)

optimal_cost = references[instance.name]["optimal_cost"]
```

The original tiny instance JSON files are kept unchanged.

Their `bks` fields remain null because verified optimal
costs are maintained separately in the ground-truth file.

### Optimality Gap Calculation

For a feasible solution with a positive reference cost:

    Gap (%) = (solution_cost - reference_cost)
              / reference_cost * 100

Optimality gaps are reported only for feasible solutions.

A floating-point tolerance should be used when
determining whether an algorithm reaches the
verified global optimum.

## Testing

Run the following commands individually.

### Shared Components

```bash
python test_parser.py
python test_validator.py
```

### Clarke-Wright and Fleet Repair

```bash
python test_clarke_wright.py
python test_fleet_repair.py
python test_cw_benchmarks.py
python test_cw_repaired_benchmarks.py
```

### MediDrone Instance

```bash
python test_medidrone_generator.py
python test_cw_medidrone.py
```

### Tiny Instances and Exact Optimization

```bash
python test_tiny_generator.py
python test_exact_solver.py
python test_cw_tiny.py
```

### Results Export

```bash
python export_tiny_results.py
```

All tests should be executed from the repository
root directory.

## Project Status

- Benchmark parser: Completed.
- Shared instance and solution structures: Completed.
- Shared solution validator: Completed.
- Clarke-Wright Savings: Completed.
- Fleet repair extension: Completed.
- MediDrone instance generation: Completed.
- MediDrone integration testing: Completed.
- Tiny instance generation: Completed.
- Exact CVRP solver: Completed.
- Independent global optimality verification: Completed.
- Tiny instance Clarke-Wright comparison: Completed.
- Ground-truth results export: Completed.
- Genetic Algorithm: Team member responsibility.
- Tabu Search: Team member responsibility.
- Theoretical foundations: Pending final write-up.
- Final complexity analysis: Pending completion.
- Final experimental evaluation: Pending completion.
