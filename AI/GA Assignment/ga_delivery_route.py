"""

A delivery van starts at depot A, visits B-G exactly once, and returns to A.
The GA searches for the visiting order with the shortest total distance.
"""

import random

# ----------------------------------------------------------------------
# 1. Problem data: symmetric distance matrix (km)
# ----------------------------------------------------------------------
DEPOT = "A"
CUSTOMERS = ["B", "C", "D", "E", "F", "G"]

DISTANCE = {
    "A": {"A": 0, "B": 4, "C": 8, "D": 6, "E": 7, "F": 9, "G": 5},
    "B": {"A": 4, "B": 0, "C": 5, "D": 7, "E": 3, "F": 8, "G": 6},
    "C": {"A": 8, "B": 5, "C": 0, "D": 4, "E": 6, "F": 3, "G": 7},
    "D": {"A": 6, "B": 7, "C": 4, "D": 0, "E": 5, "F": 6, "G": 8},
    "E": {"A": 7, "B": 3, "C": 6, "D": 5, "E": 0, "F": 4, "G": 6},
    "F": {"A": 9, "B": 8, "C": 3, "D": 6, "E": 4, "F": 0, "G": 5},
    "G": {"A": 5, "B": 6, "C": 7, "D": 8, "E": 6, "F": 5, "G": 0},
}

# ----------------------------------------------------------------------
# 2. GA parameters
# ----------------------------------------------------------------------
RANDOM_SEED = 42        # fixed seed -> reproducible experiment
POPULATION_SIZE = 30
GENERATIONS = 100       # (>= 50 required)
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
ELITE_COUNT = 2         # best routes copied unchanged each generation


# ----------------------------------------------------------------------
# 3. Chromosome helpers
# ----------------------------------------------------------------------
# A chromosome is a permutation of the customers, e.g. ['C','F','E','B','G','D'].
# The depot A is added at the start and end only when the distance is computed,
# so every chromosome always represents the route A -> ... -> A.

def create_random_route():
    """Return one valid chromosome: a random order of B-G (each appears once)."""
    route = CUSTOMERS[:]
    random.shuffle(route)
    return route


def create_initial_population(size):
    """Create the starting population of valid random routes."""
    return [create_random_route() for _ in range(size)]


def total_distance(route):
    """Total km of A -> route -> A (includes the return journey to the depot)."""
    full_route = [DEPOT] + route + [DEPOT]
    return sum(DISTANCE[full_route[i]][full_route[i + 1]]
               for i in range(len(full_route) - 1))


def format_route(route):
    """Pretty-print the route including the depot at both ends."""
    return " -> ".join([DEPOT] + route + [DEPOT])


# ----------------------------------------------------------------------
# 4. GA operators
# ----------------------------------------------------------------------
def tournament_selection(population):
    """Selection: pick a few random routes and return the shortest one."""
    contestants = random.sample(population, TOURNAMENT_SIZE)
    return min(contestants, key=total_distance)


def order_crossover(parent1, parent2):
    """
    Crossover (Order Crossover, OX): keeps the route valid.
    1. Copy a random slice from parent1 into the child.
    2. Fill the remaining positions with the missing locations in the
       order they appear in parent2 -> no duplicates, none missing.
    """
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size
    child[start:end + 1] = parent1[start:end + 1]

    remaining = [city for city in parent2 if city not in child]
    position = 0
    for i in range(size):
        if child[i] is None:
            child[i] = remaining[position]
            position += 1
    return child


def swap_mutation(route):
    """Mutation: swap two randomly chosen locations (route stays valid)."""
    mutated = route[:]
    i, j = random.sample(range(len(mutated)), 2)
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


# ----------------------------------------------------------------------
# 5. Main GA loop
# ----------------------------------------------------------------------
def run_genetic_algorithm():
    random.seed(RANDOM_SEED)

    population = create_initial_population(POPULATION_SIZE)
    best_route = min(population, key=total_distance)

    print(f"Generation   0 | best distance = {total_distance(best_route)} km")

    for generation in range(1, GENERATIONS + 1):
        # Sort so the shortest (fittest) routes come first
        population.sort(key=total_distance)

        # Elitism: copy the best routes unchanged into the next generation
        next_population = [route[:] for route in population[:ELITE_COUNT]]

        # Fill the rest of the new generation with children
        while len(next_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)

            if random.random() < CROSSOVER_RATE:
                child = order_crossover(parent1, parent2)
            else:
                child = parent1[:]

            if random.random() < MUTATION_RATE:
                child = swap_mutation(child)

            next_population.append(child)

        population = next_population

        generation_best = min(population, key=total_distance)
        if total_distance(generation_best) < total_distance(best_route):
            best_route = generation_best

        if generation % 10 == 0:
            print(f"Generation {generation:3d} | "
                  f"best distance = {total_distance(best_route)} km")

    return best_route


if __name__ == "__main__":
    best = run_genetic_algorithm()
    print("\n=== RESULT ===")
    print("Best route     :", format_route(best))
    print("Total distance :", total_distance(best), "km")
