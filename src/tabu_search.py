# Tabu Search for CVRP (Task 5)
#
# Parts of this module were written with AI assistance (Claude),
# see Appendix B of the report.

import random
from time import perf_counter

from src.validator import evaluate_solution


# Tolerance used when comparing floating-point costs.
EPS = 1e-9


def _at(route, i, skip=None):
    """route'taki i. pozisyondaki düğümü döndürür.
    Rotanın dışına taşarsa (i < 0 veya i >= len) depo = 0 döner.
    skip: aynı rota içinde taşıma yapılıyorsa, çıkarılan müşterinin indexi.
          Bu durumda rota, o müşteri hiç yokmuş gibi okunur."""
    if skip is not None and i >= skip:
        i += 1
    if 0 <= i < len(route):
        return route[i]
    return 0


def relocate_delta(instance, routes, from_route, from_pos, to_route, to_pos):
    """Return the change in total cost (delta) if the customer at
    routes[from_route][from_pos] is moved to position to_pos of
    routes[to_route].

    Only 3 edges are removed and 3 edges are added, so the delta is
    computed in O(1) time without re-evaluating the whole solution.
    delta < 0 means the move reduces the total cost.

    Meaning of to_pos:
      - different routes: 0 .. len(routes[to_route])
      - same route:       0 .. len(routes[from_route]) - 1
        (position in the route AFTER the customer has been removed)

    Capacity is NOT checked here; check route loads separately.
    The routes are not modified.
    """
    d = instance.distances

    # 1) Taşınacak müşteri
    src = routes[from_route]
    c = src[from_pos]

    # 2) Kaynak rotada c'nin önü ve arkası
    prev_c = _at(src, from_pos - 1)
    next_c = _at(src, from_pos + 1)

    # 3) Hedef rotada to_pos'un önü ve arkası
    #    (aynı rotaysa, c çıkarılmış hali üzerinden bakılır)
    tgt = routes[to_route]
    skip = from_pos if from_route == to_route else None
    prev_t = _at(tgt, to_pos - 1, skip)
    next_t = _at(tgt, to_pos, skip)

    # 4) Δ = eklenen 3 kenar − kopan 3 kenar
    removed = d[prev_c][c] + d[c][next_c] + d[prev_t][next_t]
    added   = d[prev_c][next_c] + d[prev_t][c] + d[c][next_t]
    return added - removed


def tabu_search(
    instance,
    initial_solution,
    time_limit=30.0,
    min_tenure=7,
    max_tenure=13,
    seed=None
):
    """Improve a feasible CVRP solution with Tabu Search.

    Neighbourhood: relocate moves (one customer is moved to another
    position, in the same route or in another route).

    Rules:
      - Capacity is a hard constraint: overloaded moves are skipped.
      - The best admissible move is applied in every iteration,
        even if it makes the solution worse.
      - Tabu list: after a customer leaves a route, moving it back to
        that route is forbidden for a random number of iterations
        (the tenure, between min_tenure and max_tenure).
      - Aspiration: a tabu move is allowed if it gives a new best cost.
      - Stopping criterion: wall-clock time limit (seconds).

    The seed controls the random tenure and the random choice between
    equally good moves, so different seeds give different runs.

    Returns:
      best_solution: Solution object, independently evaluated by the validator.
      stats: dictionary with the number of iterations and the
             convergence history as a list of (seconds, best cost).
    """
    rng = random.Random(seed)

    demands = instance.demands
    capacity = instance.capacity

    # Working copies, so the initial solution is never modified.
    routes = [route.copy() for route in initial_solution.routes]
    loads = list(initial_solution.route_loads)
    current_cost = initial_solution.cost

    # Best solution found so far.
    best_routes = [route.copy() for route in routes]
    best_cost = current_cost

    # Tabu list: (customer, route index) -> last forbidden iteration.
    tabu = {}

    start_time = perf_counter()
    history = [(0.0, best_cost)]
    iteration = 0

    while perf_counter() - start_time < time_limit:

        best_move = None
        best_delta = float("inf")
        ties = 0

        # ------------------------------------------
        # 1) Examine every relocate move.
        # ------------------------------------------
        for from_route in range(len(routes)):

            for from_pos in range(len(routes[from_route])):

                customer = routes[from_route][from_pos]

                for to_route in range(len(routes)):

                    same_route = from_route == to_route

                    # Capacity check: O(1) thanks to the stored loads.
                    if (not same_route and
                            loads[to_route] + demands[customer] > capacity):
                        continue

                    # Allowed insertion positions (see relocate_delta).
                    if same_route:
                        last_pos = len(routes[to_route]) - 1
                    else:
                        last_pos = len(routes[to_route])

                    for to_pos in range(last_pos + 1):

                        # Putting the customer back where it was
                        # changes nothing, so skip it.
                        if same_route and to_pos == from_pos:
                            continue

                        delta = relocate_delta(
                            instance, routes,
                            from_route, from_pos,
                            to_route, to_pos
                        )

                        # Tabu status with aspiration criterion.
                        is_tabu = (
                            tabu.get((customer, to_route), -1) >= iteration
                        )
                        new_best = current_cost + delta < best_cost - EPS

                        if is_tabu and not new_best:
                            continue

                        # Keep the best move; break ties randomly.
                        if delta < best_delta - EPS:
                            best_delta = delta
                            best_move = (from_route, from_pos, to_route, to_pos)
                            ties = 1

                        elif abs(delta - best_delta) <= EPS:
                            ties += 1
                            if rng.randrange(ties) == 0:
                                best_move = (from_route, from_pos, to_route, to_pos)

        # No admissible move exists: stop the search.
        if best_move is None:
            break

        # ------------------------------------------
        # 2) Apply the selected move.
        # ------------------------------------------
        from_route, from_pos, to_route, to_pos = best_move

        customer = routes[from_route].pop(from_pos)
        routes[to_route].insert(to_pos, customer)

        loads[from_route] -= demands[customer]
        loads[to_route] += demands[customer]

        current_cost += best_delta

        # ------------------------------------------
        # 3) Update the tabu list: the customer may not
        #    return to the route it has just left.
        # ------------------------------------------
        tenure = rng.randint(min_tenure, max_tenure)
        tabu[(customer, from_route)] = iteration + tenure

        # ------------------------------------------
        # 4) Remember the best solution found so far.
        # ------------------------------------------
        if current_cost < best_cost - EPS:
            best_cost = current_cost
            best_routes = [route.copy() for route in routes]
            history.append((perf_counter() - start_time, best_cost))

        iteration += 1

    # Empty routes are unused vehicles, so they are removed.
    final_routes = [route for route in best_routes if route]

    # Independent evaluation with the shared validator.
    best_solution = evaluate_solution(instance, final_routes)

    stats = {
        "iterations": iteration,
        "time": perf_counter() - start_time,
        "history": history
    }

    return best_solution, stats
