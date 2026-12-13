import random
import numpy as np
from gene import Gene
from individual import IndividualCircuit
from qiskit import QuantumCircuit
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from qiskit.quantum_info import Statevector


# GA Settings
# -- Circuit problem settings --
num_qubits = 4
max_grid_layers = 40
# Used for generating similar target to individuals
depth_tolerance = 5

# -- Used in generation loop --
pop_size = 200
num_generations = 200
elite_count = 15

# -- Mutation and crossover
gates_mutated_rate = 0.35
mutation_rate = 0.3
crossover_rate = 0.7

# -- Used in selection (filters out fidelity between low at start and high at end)
min_fid_threshold_start = 0.05
min_fid_threshold_end = 0.3

# -- Used for sbx crossover --
eta_c = 10
# SBX Crossover Schedule
sbx_start_gen = 100         # when to start increasing SBX usage
sbx_end_gen = 200           # when to reach final SBX probability
sbx_prob_start = 0.3        # initial SBX probability
sbx_prob_end = 0.9          # final SBX probability

# -- Used for hybrid local search
n_hls=10    # The number of individuals nudged towards elite
local_search_steps = 1  # number of steps hls is evaluated (0 = off)
smart_mutation_rate=0.1
smart_param_sigma=0.05
smart_dropout_rate=0.02
smart_shuffle_prob=0.05
hls_success = 0
# acceptible hls size threshold
hls_size_threshold = 1.3

# -- Used for fitness function --
fid_weight = 1
size_weight = 1

crossover_stats = {
    'column_single_point': {'total': 0, 'improved': 0},
    'column_multi_point': {'total': 0, 'improved': 0},
    'blockwise': {'total': 0, 'improved': 0}
}

new_crossover_methods = ['column_single_point', 'column_multi_point', 'blockwise']

def select_elite_by_fidelity_threshold(population, fitnesses, elite_count, threshold):
    #filters out low fidelity individuals
    filtered = [(ind, fit) for ind, fit in zip(population, fitnesses) if fit[0] > threshold]
    if len(filtered) < elite_count:
        filtered = list(zip(population, fitnesses))

    filtered_pop, filtered_fits = zip(*filtered)
    fronts = non_dominated_sorting(filtered_pop, filtered_fits)
    elite = []

    #selects elite based on front rank and crowding distance
    for front in fronts:
        front_inds = [filtered_pop[i] for i in front]
        front_fits = [filtered_fits[i] for i in front]
        distances = crowding_distance(front_fits)
        sorted_front = sorted(zip(front, distances), key=lambda x: -x[1])
        for i, _ in sorted_front:
            elite.append(filtered_pop[i])
            if len(elite) == elite_count:
                return elite
    return elite

def set_target_with_depth_tolerance(num_qubits, target_depth, tolerance=5, max_attempts=1000):
    for _ in range(max_attempts):
        candidate = IndividualCircuit.random(num_qubits, target_depth * 2)
        actual_depth = candidate.to_qiskit().depth()
        if abs(actual_depth - target_depth) <= tolerance:
            return candidate, candidate.to_qiskit()
    raise ValueError("Failed to generate target circuit with required depth tolerance")

def set_initial_population(qbit, pop_depth, size):
    return [IndividualCircuit(qbit, random.randint(int(pop_depth * 0.3), pop_depth)) for _ in range(size)]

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


def size_biased_fidelity_selection(population, target_qc, fidelity_threshold, num_parents):
    """
    Selects individuals with fidelity > threshold using roulette-wheel selection
    biased towards smaller circuit size.

    Args:
        population: list of IndividualCircuits
        target_qc: target QuantumCircuit
        fidelity_threshold: minimum fidelity required
        num_parents: number of parents to select

    Returns:
        list of selected individuals
    """
    # Filter individuals above the fidelity threshold
    eligible = [(ind, ind.combined_fitness(target_sv)) for ind in population]
    eligible = [(ind, fit[0], fit[1]) for ind, fit in eligible if fit[0] >= fidelity_threshold]

    if not eligible:
        raise ValueError("No individuals meet the fidelity threshold.")

    # Extract sizes (smaller is better)
    sizes = np.array([size for _, _, size in eligible], dtype=np.float64)
    max_size = np.max(sizes)
    min_size = np.min(sizes)

    # Normalize sizes so that smaller circuits get higher probabilities
    norm_scores = (max_size - sizes) + 1e-8  # Avoid zero division
    prob_dist = norm_scores / np.sum(norm_scores)

    # Roulette wheel selection
    selected_indices = np.random.choice(len(eligible), size=num_parents, p=prob_dist)
    selected = [eligible[i][0] for i in selected_indices]

    return selected

def get_elite_boundary_hls_candidates(population, fidelity_map, elite_count, n_hls=10):
    # Sort population by fidelity (descending)
    sorted_population = sorted(population, key=lambda ind: fidelity_map[id(ind)], reverse=True)

    # Take the n_hls individuals *after* the elite group
    hls_boundary = sorted_population[elite_count:elite_count + n_hls]

    # Return deep copies to avoid modifying originals during local search
    return [ind.copy() for ind in hls_boundary]


# Main
# Target and Population initialisation
target_circ, target_qc = set_target_with_depth_tolerance(num_qubits, max_grid_layers, depth_tolerance)
target_sv = Statevector.from_instruction(target_qc)
population = set_initial_population(num_qubits, max_grid_layers, pop_size)

# List and counter initialisation
fitness_progress = []
size_progress = []
elite_fidelity_progress = []
structure_logs = []
best_fids, avg_fids, worst_fids = [], [], []
hls_best_fids, hls_avg_fids, hls_worst_fids = [], [], []
hls_best_sizes, hls_avg_sizes, hls_worst_sizes = [], [], []
hls_population = []

crossover_total = 0
crossover_wins = 0 # if any crossover outperforms both parents
sbx_total_attempts = 0
sbx_triggered = 0
sbx_successes = 0  # if SBX child outperforms both parents


for generation in range(num_generations):
    # Step 0 : reset mutation flag to False
    for ind in population:
        ind.was_mutated = False

    # Step 1: Evaluate raw fitnesses once
    raw_fitnesses = [ind.combined_fitness(target_sv) for ind in population]
    fidelity_map = {id(ind): f[0] for ind, f in zip(population, raw_fitnesses)}
    size_map = {id(ind): f[1] for ind, f in zip(population, raw_fitnesses)}

    fidelities = list(fidelity_map.values())
    sizes = list(size_map.values())
    max_size = max(sizes) or 1

    best_fids.append(max(fidelities))
    avg_fids.append(np.mean(fidelities))
    worst_fids.append(min(fidelities))

    # Parameters
    fidelity_threshold = 0.6
    max_allowed_size = target_qc.depth()

    # Step 2: Identify high-fidelity but oversized individuals
    hls_candidates = get_elite_boundary_hls_candidates(population, fidelity_map, elite_count, n_hls)

    # Step 3: Normalized fitness for NSGA-II
    fitnesses = [(fidelity_map[id(ind)] * fid_weight, 1 - (size_map[id(ind)] / max_size) + size_weight)
                 for ind in population]

    best_index = np.argmax(fidelities)
    best_individual = population[best_index].copy()

    # Step 4: Elite selection
    progress = generation / num_generations
    min_fidelity_threshold = min_fid_threshold_start + (min_fid_threshold_end - min_fid_threshold_start) * progress
    elite = select_elite_by_fidelity_threshold(population, fitnesses, elite_count, min_fidelity_threshold)
    elite_fidelity_progress.append(max(fidelity_map[id(ind)] for ind in elite))

    # Step 5: Hybrid Hill Climb
    # ----------HYBRID LOCAL SEARCH--------------

    # Use current population before generating children or merging HLS
    with ThreadPoolExecutor() as executor:
        population_fitnesses = list(executor.map(lambda ind: ind.combined_fitness(target_sv), population))

    fidelity_map = {id(ind): f[0] for ind, f in zip(population, population_fitnesses)}
    size_map = {id(ind): f[1] for ind, f in zip(population, population_fitnesses)}

    hls_fitnesses_before = [ind.combined_fitness(target_sv) for ind in hls_candidates]
    for ind in hls_candidates:
        for _ in range(local_search_steps):
            if not ind.was_mutated:
                ind.smart_mutate(smart_mutation_rate, smart_param_sigma, smart_dropout_rate, smart_shuffle_prob)
    hls_fitnesses_after = [ind.combined_fitness(target_sv) for ind in hls_candidates]

    with ThreadPoolExecutor() as executor:
        hls_fitnesses = list(executor.map(lambda ind: ind.combined_fitness(target_sv), hls_candidates))

    #adds better individuals back into the population
    hls_pool = []
    for ind, fit_before, fit_after in zip(hls_candidates, hls_fitnesses_before, hls_fitnesses_after):
        if fit_after[0] > fit_before[0] and fit_after[1] <= int(max_size) * hls_size_threshold:  # Compare fidelity only
            hls_pool.append(ind)
            hls_success += 1

    # Track progress separately for HLS
    hls_fids = [fit[0] for fit in hls_fitnesses]
    hls_sizes = [fit[1] for fit in hls_fitnesses]

    hls_best_fids.append(max(hls_fids) if hls_fids else 0)
    hls_avg_fids.append(np.mean(hls_fids) if hls_fids else 0)
    hls_worst_fids.append(min(hls_fids) if hls_fids else 0)

    hls_best_sizes.append(max(hls_sizes) if hls_sizes else 0)
    hls_avg_sizes.append(np.mean(hls_sizes) if hls_sizes else 0)
    hls_worst_sizes.append(np.min(hls_sizes) if hls_sizes else 0)

    #re evaluate this for data loggin
    hls_population += hls_pool

    # ----------HYBRID LOCAL SEARCH--------------

    # Step 6: Generate children
    children = []
    for _ in range(pop_size - elite_count):
        if random.random() < crossover_rate:
            p1, p2 = size_biased_fidelity_selection(population, target_qc, fidelity_threshold=0.1, num_parents=2)

            # Calculate SBX probability ramp
            if generation < sbx_start_gen:
                sbx_chance = sbx_prob_start
            elif generation >= sbx_end_gen:
                sbx_chance = sbx_prob_end
            else:
                ramp_progress = (generation - sbx_start_gen) / (sbx_end_gen - sbx_start_gen)
                sbx_chance = sbx_prob_start + (sbx_prob_end - sbx_prob_start) * ramp_progress

            use_sbx = random.random() < sbx_chance

            if use_sbx:
                sbx_total_attempts += 1
                child, triggered = p1.sbx_crossover(p2, eta_c)
                if triggered:
                    sbx_triggered += 1
            else:
                method = random.choice(new_crossover_methods)
                if method == 'column_single_point':
                    child = p1.column_single_point_crossover(p2)
                elif method == 'column_multi_point':
                    child = p1.column_multi_point_crossover(p2)
                elif method == 'blockwise':
                    child = p1.blockwise_crossover(p2)

            if not child.was_mutated:
                if random.random() < mutation_rate:
                    child.mutate(gates_mutated_rate)

            fid1 = fidelity_map.get(id(p1), p1.combined_fitness(target_sv)[0])
            fid2 = fidelity_map.get(id(p2), p2.combined_fitness(target_sv)[0])
            child_fid = child.combined_fitness(target_sv)[0]
            crossover_total += 1

            if child_fid > max(fid1, fid2) and use_sbx:
                sbx_successes += 1

            if child_fid > max(fid1, fid2):
                crossover_wins += 1

        else:
            parent = random.choice(elite)
            child = IndividualCircuit(num_qubits, max_grid_layers)
            child.gene_grid = [[g.copy() if g else None for g in row] for row in parent.gene_grid]
            child.depth = len(child.gene_grid)
            if not child.was_mutated:
                child.mutate(gates_mutated_rate)

        children.append(child)

    # Step 7: Combine and evaluate
    combined_population = elite + children + hls_population


    # Step 8: Final fitness and sorting
    final_fitnesses = [ind.combined_fitness(target_sv) for ind in combined_population]
    fidelities = [f[0] for f in final_fitnesses]
    sizes = [f[1] for f in final_fitnesses]
    max_size = max(sizes) or 1
    fitnesses = [(fidelities[i] * fid_weight, 1 - (sizes[i] / max_size) + size_weight)
                 for i in range(len(combined_population))]

    fronts = non_dominated_sorting(combined_population, fitnesses)
    new_population = []
    for front in fronts:
        front_inds = [combined_population[i] for i in front]
        front_fits = [fitnesses[i] for i in front]
        distances = crowding_distance(front_fits)
        sorted_front = sorted(zip(front_inds, distances), key=lambda x: -x[1])
        for ind, _ in sorted_front:
            if len(new_population) < pop_size:
                new_population.append(ind)
            else:
                break
        if len(new_population) >= pop_size:
            break

    # Step 9: Novelty and reinsertion
    novelty_count = int(0.05 * pop_size)
    new_population[-novelty_count:] = [IndividualCircuit.random(num_qubits, max_grid_layers) for _ in range(novelty_count)]
    new_population[0] = best_individual.copy()
    population = new_population

    # Step 10: Track progress
    fitness_progress.append(best_individual.combined_fitness(target_sv)[0])
    size_progress.append(best_individual.combined_fitness(target_sv)[1])
    structure_logs.append(best_individual.structure_vs_size())

    print(f"Gen {generation + 1}: HLS candidates = {len(hls_candidates)}")
    print(f"Gen {generation + 1} | Best Fidelity: {best_individual.combined_fitness(target_sv)[0]:.4f}"
          f" | Size: {best_individual.combined_fitness(target_sv)[1]:.2f}")
    print(f"Fidelities: min={min(fidelities):.4f}, max={max(fidelities):.4f}")

    if crossover_total > 0:
        print(f"📈 Crossover helped in {crossover_wins}/{crossover_total} "
              f"({100 * crossover_wins / crossover_total:.1f}%) cases.")
    if generation >= 100:
        print(f"🔷 SBX Attempts: {sbx_total_attempts} | Triggered: {sbx_triggered} | "
              f"Improved Offspring: {sbx_successes} ({100 * sbx_successes / sbx_total_attempts:.1f}%)")
    #for ind, fb, fa in zip(hls_candidates, hls_fitnesses_before, hls_fitnesses_after):
        #print(f"Before: {fb[0]:.4f}, After: {fa[0]:.4f}")
    print("HLS Success: " + str(hls_success) + " HLS %: " + str(hls_success / ((generation + 1) * n_hls)))

# ================================================
# 🔷 Fidelity Over Generations
plt.figure(figsize=(6, 4))
plt.plot(fitness_progress, color='dodgerblue')
plt.ylim(0, 1)
plt.xlabel("Generation")
plt.ylabel("Fidelity")
plt.title("Fidelity Over Generations")
plt.grid(True)
plt.show()

# ================================================
# 🟠 Size Over Generations
plt.figure(figsize=(6, 4))
plt.plot(size_progress, color='darkorange')
plt.xlabel("Generation")
plt.ylabel("Circuit Size")
plt.title("Size Over Generations")
plt.grid(True)
plt.show()

# ================================================
# 🟢 Population Fidelity Stats Over Generations
plt.figure(figsize=(6, 4))
plt.plot(best_fids, label='Best Fidelity', color='green')
plt.plot(avg_fids, label='Average Fidelity', color='gray')
plt.plot(worst_fids, label='Worst Fidelity', color='red')
plt.ylim(0, 1)
plt.xlabel("Generation")
plt.ylabel("Fidelity")
plt.title("Population Fidelity Statistics")
plt.legend()
plt.grid(True)
plt.show()

# ================================================
# 🧠 Final Side-by-side Circuit Visualization
target_qc = target_circ.to_qiskit()
final_best = max(population, key=lambda ind: ind.combined_fitness(target_sv)[0])
best_qc = final_best.to_qiskit()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
target_qc.draw('mpl', ax=axes[0])
axes[0].set_title(f"Target Circuit\nSize: {target_qc.size()}")

best_qc.draw('mpl', ax=axes[1])
axes[1].set_title(f"Best Evolved Circuit\nSize: {best_qc.size()}")
plt.tight_layout()
plt.show()

# ================================================
# Fidelity vs HLS Fidelity
plt.figure(figsize=(6, 4))
plt.plot(best_fids, label="Main Best Fidelity", color='blue')
plt.plot(hls_best_fids, label="HLS Best Fidelity", color='navy', linestyle='--')
plt.plot(hls_avg_fids, label="HLS Avg Fidelity", color='skyblue')
plt.plot(hls_worst_fids, label="HLS Worst Fidelity", color='lightblue', linestyle='--')
plt.xlabel("Generation")
plt.ylabel("Fidelity")
plt.title("Fidelity Over Generations")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ================================================
# Size vs HLS Size
plt.figure(figsize=(6, 4))
plt.plot(size_progress, label="Main Best Size", color='skyblue')
plt.plot(hls_best_sizes, label="HLS Best Size", color='darkorange')
plt.plot(hls_avg_sizes, label="HLS Avg Size", color='orange')
plt.plot(hls_worst_sizes, label="HLS Worst Size", color='red', linestyle='--')
plt.xlabel("Generation")
plt.ylabel("Circuit Size")
plt.title("Size Over Generations")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
