# Tabu Search for CVRP (Task 5)
#
# Parts of this module were written with AI assistance (Claude),
# see Appendix B of the report.

import random
from time import perf_counter

from src.validator import evaluate_solution


# Tolerance used when comparing floating-point costs.
EPS = 1e-9

# All neighbourhoods implemented in this module.
ALL_MOVES = ("relocate", "swap", "2opt")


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


# ==========================================
# DELTA EVALUATION (all O(1))
# ==========================================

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


def swap_delta(instance, routes, route_a, pos_a, route_b, pos_b):
    """Return the change in total cost if customer a = routes[route_a][pos_a]
    and customer b = routes[route_b][pos_b] exchange their places.

    The two routes must be different. Each customer takes the exact
    position of the other one, so 4 edges are removed and 4 edges are
    added: O(1) time.

    Capacity is NOT checked here. The routes are not modified.
    """
    d = instance.distances

    ra = routes[route_a]
    rb = routes[route_b]

    a = ra[pos_a]
    b = rb[pos_b]

    # Neighbours of a in its route and of b in its route (0 = depot).
    prev_a = _at(ra, pos_a - 1)
    next_a = _at(ra, pos_a + 1)
    prev_b = _at(rb, pos_b - 1)
    next_b = _at(rb, pos_b + 1)

    # Edges around a and b disappear ...
    removed = d[prev_a][a] + d[a][next_a] + d[prev_b][b] + d[b][next_b]

    # ... and b now sits between prev_a and next_a, a between prev_b and next_b.
    added = d[prev_a][b] + d[b][next_a] + d[prev_b][a] + d[a][next_b]

    return added - removed


def two_opt_delta(instance, routes, route, i, j):
    """Return the change in total cost if the segment
    routes[route][i .. j] (i < j) is reversed.

    Example: [1, 2, 3, 4, 5] with i = 1, j = 3 becomes [1, 4, 3, 2, 5].

    Only the two edges at the ends of the segment change. The edges
    inside the segment are traversed in the opposite direction, which
    costs the same because the distances are symmetric. O(1) time.

    The load of the route does not change, so no capacity check is
    needed. The routes are not modified.
    """
    d = instance.distances
    r = routes[route]

    first = r[i]
    last = r[j]

    before = _at(r, i - 1)   # node before the segment (or depot)
    after = _at(r, j + 1)    # node after the segment (or depot)

    removed = d[before][first] + d[last][after]
    added = d[before][last] + d[first][after]

    return added - removed


# ==========================================
# NEIGHBOURHOOD
# ==========================================

def _neighbourhood(instance, routes, loads, moves, intra_improving_only=True):
    """Yield (delta, move) for every capacity-feasible move.

    A move is a tuple whose first element is its type:
      ("relocate", from_route, from_pos, to_route, to_pos)
      ("swap", route_a, pos_a, route_b, pos_b)
      ("2opt", route, i, j)

    If intra_improving_only is True, moves that stay inside one route
    (2-opt and relocate within the same route) are only offered when
    they reduce the cost. Worsening moves are then only possible
    between routes, which is what helps the search escape local optima.
    """
    demands = instance.demands
    capacity = instance.capacity
    n_routes = len(routes)

    # ---------- Relocate ----------
    if "relocate" in moves:
        for from_route in range(n_routes):
            for from_pos in range(len(routes[from_route])):
                customer = routes[from_route][from_pos]

                for to_route in range(n_routes):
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
                            from_route, from_pos, to_route, to_pos
                        )

                        # Inside one route: only improving moves.
                        if (same_route and intra_improving_only
                                and delta >= -EPS):
                            continue

                        yield delta, ("relocate", from_route, from_pos,
                                      to_route, to_pos)

    # ---------- Swap (between two different routes) ----------
    if "swap" in moves:
        for route_a in range(n_routes):
            for route_b in range(route_a + 1, n_routes):
                for pos_a in range(len(routes[route_a])):
                    qa = demands[routes[route_a][pos_a]]

                    for pos_b in range(len(routes[route_b])):
                        qb = demands[routes[route_b][pos_b]]

                        # Both routes must still respect the capacity.
                        if loads[route_a] - qa + qb > capacity:
                            continue
                        if loads[route_b] - qb + qa > capacity:
                            continue

                        delta = swap_delta(
                            instance, routes, route_a, pos_a, route_b, pos_b
                        )
                        yield delta, ("swap", route_a, pos_a, route_b, pos_b)

    # ---------- 2-opt (inside one route) ----------
    if "2opt" in moves:
        for route in range(n_routes):
            length = len(routes[route])
            for i in range(length - 1):
                for j in range(i + 1, length):
                    delta = two_opt_delta(instance, routes, route, i, j)

                    # Inside one route: only improving moves.
                    if intra_improving_only and delta >= -EPS:
                        continue

                    yield delta, ("2opt", route, i, j)


def _is_tabu(move, routes, tabu, iteration):
    """Check whether a move is forbidden by the tabu list.

    Tabu attributes:
      - (customer, route): the customer may not enter this route,
        because it left it a few iterations ago.
      - ("2opt", a, b): the segment between customers a and b may not
        be reversed again (that would undo the previous 2-opt move).
    """
    kind = move[0]

    if kind == "relocate":
        _, from_route, from_pos, to_route, to_pos = move
        customer = routes[from_route][from_pos]
        return tabu.get((customer, to_route), -1) >= iteration

    if kind == "swap":
        _, route_a, pos_a, route_b, pos_b = move
        a = routes[route_a][pos_a]
        b = routes[route_b][pos_b]
        return (tabu.get((a, route_b), -1) >= iteration or
                tabu.get((b, route_a), -1) >= iteration)

    # 2-opt
    _, route, i, j = move
    a, b = routes[route][i], routes[route][j]
    key = ("2opt", min(a, b), max(a, b))
    return tabu.get(key, -1) >= iteration


def _apply_move(move, routes, loads, demands):
    """Apply a move in place and return the tabu attributes
    that forbid undoing it."""
    kind = move[0]

    if kind == "relocate":
        _, from_route, from_pos, to_route, to_pos = move
        customer = routes[from_route].pop(from_pos)
        routes[to_route].insert(to_pos, customer)
        loads[from_route] -= demands[customer]
        loads[to_route] += demands[customer]
        return [(customer, from_route)]

    if kind == "swap":
        _, route_a, pos_a, route_b, pos_b = move
        a = routes[route_a][pos_a]
        b = routes[route_b][pos_b]
        routes[route_a][pos_a] = b
        routes[route_b][pos_b] = a
        loads[route_a] += demands[b] - demands[a]
        loads[route_b] += demands[a] - demands[b]
        return [(a, route_a), (b, route_b)]

    # 2-opt: reverse the segment i..j (loads do not change).
    _, route, i, j = move
    a, b = routes[route][i], routes[route][j]
    routes[route][i:j + 1] = routes[route][i:j + 1][::-1]
    return [("2opt", min(a, b), max(a, b))]


# ==========================================
# TABU SEARCH
# ==========================================

def tabu_search(
    instance,
    initial_solution,
    time_limit=30.0,
    min_tenure=15,   # chosen with the tenure study (results/tenure_study.csv)
    max_tenure=25,
    seed=None,
    moves=ALL_MOVES,
    intra_improving_only=True
):
    """Improve a feasible CVRP solution with Tabu Search.

    Neighbourhoods (parameter moves): relocate, swap and 2-opt.

    Rules:
      - Capacity is a hard constraint: overloaded moves are skipped.
      - The best admissible move of all neighbourhoods is applied in
        every iteration, even if it makes the solution worse.
      - With intra_improving_only=True (default), moves inside one route
        (2-opt, relocate in the same route) are only used when they
        improve the cost; worsening moves are always between routes.
      - Tabu list: the attributes returned by _apply_move are forbidden
        for a random number of iterations (the tenure, between
        min_tenure and max_tenure).
      - Aspiration: a tabu move is allowed if it gives a new best cost.
      - Stopping criterion: wall-clock time limit (seconds).

    The seed controls the random tenure and the random choice between
    equally good moves, so different seeds give different runs.

    Returns:
      best_solution: Solution object, independently evaluated by the validator.
      stats: dictionary with the number of iterations, the running time,
             how often each move type was applied, the convergence
             history as a list of (seconds, best cost) and, in
             history_iterations, the iteration of each history entry.
    """
    rng = random.Random(seed)
    demands = instance.demands

    # Working copies, so the initial solution is never modified.
    routes = [route.copy() for route in initial_solution.routes]
    loads = list(initial_solution.route_loads)
    current_cost = initial_solution.cost

    # Best solution found so far.
    best_routes = [route.copy() for route in routes]
    best_cost = current_cost

    # Tabu list: attribute -> last iteration in which it is forbidden.
    tabu = {}

    start_time = perf_counter()
    history = [(0.0, best_cost)]
    history_iterations = [0]
    move_counts = {kind: 0 for kind in moves}
    iteration = 0

    while perf_counter() - start_time < time_limit:

        best_move = None
        best_delta = float("inf")
        ties = 0

        # ------------------------------------------
        # 1) Examine every move of every neighbourhood.
        # ------------------------------------------
        for delta, move in _neighbourhood(
            instance, routes, loads, moves, intra_improving_only
        ):

            # Tabu status with aspiration criterion.
            if _is_tabu(move, routes, tabu, iteration):
                new_best = current_cost + delta < best_cost - EPS
                if not new_best:
                    continue

            # Keep the best move; break ties randomly.
            if delta < best_delta - EPS:
                best_delta = delta
                best_move = move
                ties = 1

            elif abs(delta - best_delta) <= EPS:
                ties += 1
                if rng.randrange(ties) == 0:
                    best_move = move

        # No admissible move exists: stop the search.
        if best_move is None:
            break

        # ------------------------------------------
        # 2) Apply the selected move.
        # ------------------------------------------
        new_tabu = _apply_move(best_move, routes, loads, demands)
        current_cost += best_delta
        move_counts[best_move[0]] += 1

        # ------------------------------------------
        # 3) Update the tabu list.
        # ------------------------------------------
        tenure = rng.randint(min_tenure, max_tenure)
        for attribute in new_tabu:
            tabu[attribute] = iteration + tenure

        # ------------------------------------------
        # 4) Remember the best solution found so far.
        # ------------------------------------------
        if current_cost < best_cost - EPS:
            best_cost = current_cost
            best_routes = [route.copy() for route in routes]
            history.append((perf_counter() - start_time, best_cost))
            history_iterations.append(iteration + 1)

        iteration += 1

    # Empty routes are unused vehicles, so they are removed.
    final_routes = [route for route in best_routes if route]

    # Independent evaluation with the shared validator.
    best_solution = evaluate_solution(instance, final_routes)

    stats = {
        "iterations": iteration,
        "time": perf_counter() - start_time,
        "move_counts": move_counts,
        "history": history,
        "history_iterations": history_iterations
    }

    return best_solution, stats