# Task 6 – Complexity of the Genetic Algorithm

Notation: n = number of customers, K = vehicle limit, P = population size (50),
b = largest number of customers that fit in one route (b ≤ n), G = number of generations.

## Building blocks

| Part | File | Time | Why |
|---|---|---|---|
| Split, unlimited fleet | `src/split.py` | O(n·b) ⊆ O(n²) | For every start i, the inner loop extends the route until capacity is exceeded (at most b steps). Each step updates load and cost in O(1). |
| Split with fleet limit | `src/split.py` | O(K·n·b) ⊆ O(K·n²) | Same as above, repeated for every route count k = 1..K. |
| Recurrence | | | `best[k][j] = min over i<j of best[k-1][i] + cost(tour[i..j-1])`, only if `load(tour[i..j-1]) ≤ Q`. Answer: `min over k ≤ K of best[k][n]`. |
| Order crossover (OX) | `src/genetic_operators.py` | O(n) | Copy one segment, then one pass over parent 2 with a set for "already used". |
| Swap / inversion / insertion mutation | `src/genetic_operators.py` | O(n) | List copy plus O(n) change. |
| Binary tournament | `src/genetic_operators.py` | O(1) | Two random indices, one comparison. |
| Duplicate check | `src/genetic_algorithm.py` | O(n + P) | Hash of the tour as a tuple (O(n)) plus fitness lookup in a list (O(P)). |
| Local search, one pass | `src/local_search.py` | O(n²) | Relocate: n customers × at most n + K insert positions, each delta is O(1) (only 3 edges change). 2-opt: Σ\|r\|² ≤ n² segment pairs, each delta O(1). |
| Clarke–Wright start | `src/clarke_wright.py` | O(n² log n) | Sorting the n² savings. Done once. |
| Nearest-neighbor start | `src/genetic_algorithm.py` | O(n²) | n steps, each scans the unvisited customers. Done once. |

## One generation

- Elitism: sorting the population, O(P log P).
- P children, each: tournament O(1) + OX O(n) + mutation O(n) + decode O(K·n·b) + duplicate check O(n + P).
- With probability `ls_rate` a child also gets local search: O(m·n²), where m is the number of improving moves found. m has no small worst-case bound (every move strictly lowers the cost, so it ends, but the number of steps is not polynomially bounded in theory); in practice it is small because children of good parents are already close to a local optimum.

**Without local search:** O(P·K·n·b) ⊆ O(P·K·n²) per generation, so the whole run is O(G·P·K·n²).
Split dominates; the genetic operators are only O(P·n).

**With local search:** O(P·K·n² + ls_rate·P·m·n²) per generation.

The run stops at the wall-clock limit, so in the experiments G is decided by the time budget:
larger instances get fewer generations (see `generations` in `results/ga/ga_runs.csv`).

## Memory

- Distance matrix: O(n²) (shared, read only).
- Population: O(P·n).
- Split tables `best` and `pred`: O(K·n).
- Convergence history: O(number of improvements).

Total: O(n² + P·n + K·n).

## Empirical validation (log–log)

Script: `run_ga_scaling.py` (random MediDrone-like instances, Q = 100, demand 1..30,
K = ⌈total demand / Q⌉ + 1, so L ≈ Q / mean demand ≈ 6.5 is constant and K grows linearly with n).
Plot: `results/ga/scaling_loglog.png`, data: `results/ga/scaling.csv`.

| n | K | split (ms) | split_with_fleet (ms) | one generation, P = 50, no LS (ms) |
|---:|---:|---:|---:|---:|
| 25 | 6 | 0.026 | 0.091 | 5.5 |
| 50 | 10 | 0.049 | 0.238 | 16.1 |
| 100 | 18 | 0.105 | 0.874 | 60.4 |
| 200 | 33 | 0.238 | 3.520 | 218.2 |
| 400 | 62 | 0.621 | 14.356 | 922.6 |
| 800 | 122 | 1.325 | 59.844 | 4272.3 |

| Measured part | Theory (here L constant, K ∝ n) | Expected slope | Measured slope |
|---|---|---:|---:|
| split | O(n·L) | 1 | 1.16 |
| split_with_fleet | O(K·n·L) | 2 | 1.90 |
| one GA generation | O(P·K·n·L) | 2 | 1.92 |

The measured slopes match the theory. Small differences: split is a bit above 1, probably
because memory access gets slower as the lists grow (a guess, not measured); split_with_fleet is a bit below 2
because K = ⌈n·15.5/100⌉ + 1 grows slightly slower than n for small n (the +1 matters more there),
and fixed costs (creating the tables) weigh more for small n.
Hardware: Intel Xeon @ 2.30 GHz, Python 3.13 (cloud machine; final numbers should be re-run on the
team's reporting machine).
