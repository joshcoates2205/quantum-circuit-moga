"""NSGA-II building blocks: Pareto dominance, non-dominated sorting and crowding distance.

Objective vectors are (fidelity, size_term): the first objective is maximised and the
second is minimised.
"""
import numpy as np


def dominates(f1, f2):
    better_or_equal = all(a >= b if i == 0 else a <= b for i, (a, b) in enumerate(zip(f1, f2)))
    strictly_better = any(a > b if i == 0 else a < b for i, (a, b) in enumerate(zip(f1, f2)))
    return better_or_equal and strictly_better

def non_dominated_sorting(population, fitnesses):
    fronts = []
    S = [[] for _ in range(len(population))]
    n = [0] * len(population)
    rank = [0] * len(population)

    for i, f1 in enumerate(fitnesses):
        for j, f2 in enumerate(fitnesses):
            if dominates(f1, f2):
                S[i].append(j)
            elif dominates(f2, f1):
                n[i] += 1
        if n[i] == 0:
            rank[i] = 0
            if len(fronts) == 0:
                fronts.append([])
            fronts[0].append(i)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return fronts[:-1]

def crowding_distance(fitnesses):
    num_individuals = len(fitnesses)
    num_objectives = len(fitnesses[0])
    distances = np.zeros(num_individuals)

    for m in range(num_objectives):
        sorted_indices = np.argsort([f[m] for f in fitnesses])
        distances[sorted_indices[0]] = distances[sorted_indices[-1]] = float('inf')
        f_min = fitnesses[sorted_indices[0]][m]
        f_max = fitnesses[sorted_indices[-1]][m]
        if f_max == f_min:
            continue
        for i in range(1, num_individuals - 1):
            prev_val = fitnesses[sorted_indices[i - 1]][m]
            next_val = fitnesses[sorted_indices[i + 1]][m]
            distances[sorted_indices[i]] += (next_val - prev_val) / (f_max - f_min)

    return distances
