"""
Simple local search used inside the GA (the "education" step of a memetic GA).

It takes a list of routes (customers only, depot implicit) and keeps applying
improving moves until none is left:

    relocate : take one customer out of its route and put it at the best place
               in any route (also the same route), if capacity allows.
    2-opt    : inside one route, reverse a segment if that makes the route shorter.

Every move is checked with a delta (cost change) using only the few edges that
change, so one move costs O(1) to evaluate. One full pass over all moves is O(n^2).
"""

DEPOT = 0
EPS = 1e-9


def relocate_once(instance, routes, loads):
    """Try to move one customer to a better place. Return True if a move was made."""
    d = instance.distances
    for r1, route1 in enumerate(routes):
        for p1, c in enumerate(route1):
            prev = route1[p1 - 1] if p1 > 0 else DEPOT
            nxt = route1[p1 + 1] if p1 < len(route1) - 1 else DEPOT
            # how much we save by taking c out of route1
            removal_gain = d[prev][c] + d[c][nxt] - d[prev][nxt]

            for r2, route2 in enumerate(routes):
                if r2 != r1 and loads[r2] + instance.demands[c] > instance.capacity:
                    continue
                # route2 without c (only different when r2 == r1)
                rest = route2 if r2 != r1 else route1[:p1] + route1[p1 + 1:]
                for p2 in range(len(rest) + 1):
                    if r2 == r1 and p2 == p1:
                        continue                      # same place, no move
                    a = rest[p2 - 1] if p2 > 0 else DEPOT
                    b = rest[p2] if p2 < len(rest) else DEPOT
                    insert_cost = d[a][c] + d[c][b] - d[a][b]
                    if insert_cost < removal_gain - EPS:
                        # apply the move
                        route1.pop(p1)
                        if r2 == r1:
                            route1.insert(p2, c)
                        else:
                            route2.insert(p2, c)
                            loads[r1] -= instance.demands[c]
                            loads[r2] += instance.demands[c]
                        return True
    return False


def two_opt_once(instance, routes):
    """Inside each route, reverse route[i..j] if it shortens the route."""
    d = instance.distances
    for route in routes:
        n = len(route)
        for i in range(n - 1):
            a = route[i - 1] if i > 0 else DEPOT
            for j in range(i + 1, n):
                b = route[j + 1] if j < n - 1 else DEPOT
                # old edges: a-route[i] and route[j]-b ; new: a-route[j] and route[i]-b
                delta = d[a][route[j]] + d[route[i]][b] - d[a][route[i]] - d[route[j]][b]
                if delta < -EPS:
                    route[i:j + 1] = reversed(route[i:j + 1])
                    return True
    return False


def local_search(instance, routes):
    """Improve the routes until no relocate or 2-opt move helps. Returns new routes."""
    routes = [route[:] for route in routes]
    loads = [sum(instance.demands[c] for c in route) for route in routes]
    improved = True
    while improved:
        improved = relocate_once(instance, routes, loads) or two_opt_once(instance, routes)
    return [route for route in routes if route]       # drop routes that became empty
