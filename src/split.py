"""
Split procedure (Prins, 2004) for the giant-tour Genetic Algorithm.

A giant tour is a permutation of all customers, without depot visits, e.g.
    tour = [3, 1, 4, 2]
Split cuts it into consecutive pieces; every piece becomes one route.
The order of the customers is never changed, only WHERE we cut.

Idea (shortest path in a DAG):
    Nodes  : 0, 1, ..., n   (node i = "the first i customers of the tour are served")
    Arc i->j (i < j) exists if customers tour[i], ..., tour[j-1] fit in one vehicle.
    Arc cost = cost of the route 0 -> tour[i] -> ... -> tour[j-1] -> 0.
    Answer  = shortest path from node 0 to node n.

Two versions:
    split(instance, tour)            -> no limit on the number of routes, O(n^2)
    split_with_fleet(instance, tour) -> at most K routes,                O(K * n^2)
Both return (cost, routes). If no feasible split exists: (math.inf, []).
"""

import math

DEPOT = 0


def split(instance, tour):
    """Optimal split with an unlimited number of vehicles."""
    n = len(tour)
    d = instance.distances
    Q = instance.capacity

    # best[j] = minimum cost to serve the first j customers of the tour
    # pred[j] = the position i where the last route (tour[i..j-1]) starts
    best = [math.inf] * (n + 1)
    pred = [-1] * (n + 1)
    best[0] = 0

    for i in range(n):              # the new route starts at tour[i]
        if best[i] == math.inf:
            continue
        load = 0
        inner = 0                   # distance between customers inside the route
        for j in range(i, n):       # the new route ends at tour[j]
            load += instance.demands[tour[j]]
            if load > Q:            # adding more customers only makes it heavier
                break
            if j > i:
                inner += d[tour[j - 1]][tour[j]]
            cost = d[DEPOT][tour[i]] + inner + d[tour[j]][DEPOT]
            if best[i] + cost < best[j + 1]:
                best[j + 1] = best[i] + cost
                pred[j + 1] = i

    if best[n] == math.inf:
        return math.inf, []
    return best[n], _build_routes(tour, pred)


def _build_routes(tour, pred):
    """Walk the predecessors back from n to 0 to recover the routes."""
    routes = []
    j = len(tour)
    while j > 0:
        i = pred[j]
        routes.append(tour[i:j])
        j = i
    routes.reverse()
    return routes


def split_with_fleet(instance, tour, max_routes=None):
    """Optimal split using at most K routes (K = instance.vehicle_limit by default)."""
    if max_routes is None:
        max_routes = instance.vehicle_limit
    n = len(tour)
    d = instance.distances
    Q = instance.capacity
    K = max_routes

    # best[k][j] = minimum cost to serve the first j customers with EXACTLY k routes
    # pred[k][j] = start position i of the k-th (last) route
    best = [[math.inf] * (n + 1) for _ in range(K + 1)]
    pred = [[-1] * (n + 1) for _ in range(K + 1)]
    best[0][0] = 0

    for k in range(1, K + 1):
        for i in range(n):
            if best[k - 1][i] == math.inf:
                continue
            load = 0
            inner = 0
            for j in range(i, n):
                load += instance.demands[tour[j]]
                if load > Q:
                    break
                if j > i:
                    inner += d[tour[j - 1]][tour[j]]
                cost = d[DEPOT][tour[i]] + inner + d[tour[j]][DEPOT]
                if best[k - 1][i] + cost < best[k][j + 1]:
                    best[k][j + 1] = best[k - 1][i] + cost
                    pred[k][j + 1] = i

    # Choose the best number of routes (1..K).
    best_k = -1
    best_cost = math.inf
    for k in range(1, K + 1):
        if best[k][n] < best_cost:
            best_cost = best[k][n]
            best_k = k

    if best_k == -1:
        return math.inf, []

    # Walk back: route k uses tour[pred[k][j] .. j-1].
    routes = []
    j = n
    for k in range(best_k, 0, -1):
        i = pred[k][j]
        routes.append(tour[i:j])
        j = i
    routes.reverse()
    return best_cost, routes
