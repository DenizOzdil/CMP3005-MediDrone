# Tabu Search for CVRP (Task 5)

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