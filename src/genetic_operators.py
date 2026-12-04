"""
Genetic operators for the giant-tour GA.

A chromosome (individual) is a giant tour: a list that is a permutation of the
customers, e.g. [3, 1, 4, 2].  Every operator here returns a NEW list and never
changes its inputs, so parents stay untouched.

All random choices use an `rng` object (random.Random(seed)), so every run can
be repeated exactly with the same seed.
"""


def binary_tournament(population, fitness, rng):
    """Pick two random individuals, return the one with the lower (better) fitness.

    population : list of tours
    fitness    : list of numbers, fitness[i] belongs to population[i]
    """
    a = rng.randrange(len(population))
    b = rng.randrange(len(population))
    if fitness[a] <= fitness[b]:
        return population[a]
    return population[b]


def order_crossover(parent1, parent2, rng, cut1=None, cut2=None):
    """Order Crossover (OX).

    1. Choose two cut points. Copy parent1[cut1..cut2] to the child, same positions.
    2. Walk through parent2 starting right after cut2 (wrapping around) and put
       every customer that is not yet in the child into the free positions,
       also starting right after cut2.

    The child is always a valid permutation: no customer is lost or repeated.
    cut1 / cut2 can be given for testing; otherwise they are random.
    """
    n = len(parent1)
    if cut1 is None or cut2 is None:
        cut1 = rng.randrange(n)
        cut2 = rng.randrange(n)
        if cut1 > cut2:
            cut1, cut2 = cut2, cut1

    child = [None] * n
    used = set()
    for p in range(cut1, cut2 + 1):          # step 1: copy the middle part
        child[p] = parent1[p]
        used.add(parent1[p])

    write = (cut2 + 1) % n                   # next free position in the child
    for k in range(n):                       # step 2: fill from parent2
        customer = parent2[(cut2 + 1 + k) % n]
        if customer in used:
            continue
        child[write] = customer
        used.add(customer)
        write = (write + 1) % n
    return child


def swap_mutation(tour, rng):
    """Exchange two random customers."""
    child = tour[:]
    i = rng.randrange(len(child))
    j = rng.randrange(len(child))
    child[i], child[j] = child[j], child[i]
    return child


def inversion_mutation(tour, rng):
    """Reverse a random segment (like a 2-opt move on the giant tour)."""
    child = tour[:]
    i = rng.randrange(len(child))
    j = rng.randrange(len(child))
    if i > j:
        i, j = j, i
    child[i:j + 1] = reversed(child[i:j + 1])
    return child


def insertion_mutation(tour, rng):
    """Remove one random customer and insert it at another random position."""
    child = tour[:]
    customer = child.pop(rng.randrange(len(child)))
    child.insert(rng.randrange(len(child) + 1), customer)
    return child


MUTATIONS = {
    "swap": swap_mutation,
    "inversion": inversion_mutation,
    "insertion": insertion_mutation,
}
