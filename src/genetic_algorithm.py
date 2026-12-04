"""
Genetic Algorithm for CVRP with the giant-tour + Split representation (Task 4).

One generation:
    1. Elitism: the best `elite_count` individuals go straight to the next population.
    2. Until the new population is full:
         - choose two parents with binary tournament
         - with probability crossover_rate make a child with OX, else copy parent 1
         - with probability mutation_rate apply the mutation operator
         - with probability ls_rate improve the child with local search
           (relocate + 2-opt on its routes, see local_search.py)
         - decode the child with Split to get its fitness
         - reject the child if an individual with the same tour or the same
           fitness is already in the new population (keeps diversity)
    3. Stop at the time limit or after max_generations.

The first population contains the Clarke-Wright solution and a nearest-neighbor
tour (both flattened into giant tours), the rest is random.

Fitness = total distance of the decoded solution.
If the tour cannot be split into at most K routes, we use the unlimited Split
and add PENALTY for every extra route, so such tours are allowed but lose.
"""

import math
import random
import time

from src.clarke_wright import clarke_wright_repaired
from src.genetic_operators import MUTATIONS, binary_tournament, order_crossover
from src.instance import Instance
from src.local_search import local_search
from src.solution import Solution
from src.split import split, split_with_fleet
from src.validator import evaluate_solution

PENALTY_PER_EXTRA_ROUTE = 10000
LS_RATE = 0.2          # share of children that get local search in genetic_algorithm()


def decode(instance, tour):
    """Giant tour -> (fitness, routes, feasible)."""
    cost, routes = split_with_fleet(instance, tour)
    if cost != math.inf:
        return cost, routes, True
    cost, routes = split(instance, tour)       # always possible because q_i <= Q
    extra = len(routes) - instance.vehicle_limit
    return cost + PENALTY_PER_EXTRA_ROUTE * extra, routes, False


def nearest_neighbor_tour(instance):
    """A simple good starting tour: from the depot always go to the closest
    unvisited customer. O(n^2). Used as one individual in the first population."""
    d = instance.distances
    unvisited = set(range(1, instance.n + 1))
    current = 0
    tour = []
    while unvisited:
        nearest = min(unvisited, key=lambda c: d[current][c])
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest
    return tour


def clarke_wright_tour(instance):
    """Flatten the Clarke-Wright routes into one giant tour, e.g. [[1, 3], [2]] -> [1, 3, 2].
    Split can cut it back into the same routes, so the GA starts at least this good."""
    routes = clarke_wright_repaired(instance).routes
    return [customer for route in routes for customer in route]


def improve_tour(instance, tour):
    """Split the tour into routes, improve them with local search,
    and glue the routes back into one giant tour."""
    fitness, routes, feasible = decode(instance, tour)
    if not feasible:
        return tour
    better_routes = local_search(instance, routes)
    return [customer for route in better_routes for customer in route]


def genetic_algorithm(instance: Instance, seed: int, time_limit_seconds: float) -> Solution:
    """Team entry point: run the GA for time_limit_seconds and return the best
    solution, checked by the shared validator."""
    start_tours = [clarke_wright_tour(instance), nearest_neighbor_tour(instance)]
    result = run_ga(instance, seed, time_limit=time_limit_seconds,
                    max_generations=math.inf, initial_tours=start_tours,
                    ls_rate=LS_RATE)
    return evaluate_solution(instance, result["routes"])


def run_ga(instance, seed, pop_size=25, crossover_rate=0.9, mutation_rate=0.2,
           mutation="inversion", max_generations=1000, time_limit=None,
           elite_count=2, initial_tours=None, ls_rate=0.0):
    """Run the GA. Returns a dict with the best solution and the convergence history.

    initial_tours: optional list of giant tours (e.g. from Clarke-Wright) that are
    put into the first population; the rest is random.
    """
    rng = random.Random(seed)
    mutate = MUTATIONS[mutation]
    customers = list(range(1, instance.n + 1))
    start_time = time.perf_counter()

    # ----- initial population -----
    population, fitness = [], []
    seen = set()
    candidates = [t[:] for t in (initial_tours or [])]
    attempts = 0
    while len(population) < pop_size and attempts < 100 * pop_size:
        attempts += 1
        if candidates:
            tour = candidates.pop(0)
        else:
            tour = customers[:]
            rng.shuffle(tour)
        f = decode(instance, tour)[0]
        if (tuple(tour) in seen) or (f in fitness):
            continue
        seen.add(tuple(tour))
        population.append(tour)
        fitness.append(f)

    best_index = min(range(len(population)), key=lambda i: fitness[i])
    best_tour, best_fitness = population[best_index][:], fitness[best_index]
    history = [(0.0, 0, best_fitness)]           # (seconds, generation, best fitness)
    snapshots = [(0.0, 0, best_fitness, best_tour[:])]   # same + the best tour (for animations)

    # ----- main loop -----
    generation = 0
    while generation < max_generations:
        if time_limit is not None and time.perf_counter() - start_time >= time_limit:
            break
        generation += 1

        # 1. elitism
        order = sorted(range(len(population)), key=lambda i: fitness[i])
        new_pop = [population[i] for i in order[:elite_count]]
        new_fit = [fitness[i] for i in order[:elite_count]]
        new_seen = {tuple(t) for t in new_pop}

        # 2. children
        tries = 0
        while len(new_pop) < pop_size and tries < 20 * pop_size:
            tries += 1
            p1 = binary_tournament(population, fitness, rng)
            p2 = binary_tournament(population, fitness, rng)
            if rng.random() < crossover_rate:
                child = order_crossover(p1, p2, rng)
            else:
                child = p1[:]
            if rng.random() < mutation_rate:
                child = mutate(child, rng)
            if rng.random() < ls_rate:
                child = improve_tour(instance, child)

            f = decode(instance, child)[0]
            if tuple(child) in new_seen or f in new_fit:
                continue                          # duplicate: reject
            new_pop.append(child)
            new_fit.append(f)
            new_seen.add(tuple(child))

        # If too many duplicates were rejected, fill up with random tours.
        while len(new_pop) < pop_size:
            tour = customers[:]
            rng.shuffle(tour)
            new_pop.append(tour)
            new_fit.append(decode(instance, tour)[0])

        population, fitness = new_pop, new_fit

        # 3. remember the best
        best_index = min(range(len(population)), key=lambda i: fitness[i])
        if fitness[best_index] < best_fitness:
            best_fitness = fitness[best_index]
            best_tour = population[best_index][:]
            now = time.perf_counter() - start_time
            history.append((now, generation, best_fitness))
            snapshots.append((now, generation, best_fitness, best_tour[:]))

    # last point so the convergence curve reaches the end of the run
    history.append((time.perf_counter() - start_time, generation, best_fitness))

    cost, routes, feasible = decode(instance, best_tour)
    return {
        "cost": cost if feasible else math.inf,
        "routes": routes,
        "feasible": feasible,
        "tour": best_tour,
        "generations": generation,
        "seconds": time.perf_counter() - start_time,
        "history": history,
        "snapshots": snapshots,
        "seed": seed,
    }
