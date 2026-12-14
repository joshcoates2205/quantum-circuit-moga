import random
from gene import Gene
from qiskit import QuantumCircuit
# for fidelity
from qiskit.quantum_info import Statevector, state_fidelity
# purity
from qiskit.quantum_info import purity
from qiskit.quantum_info import DensityMatrix
import numpy as np

def pad_to_same_shape(grid1, grid2, pad_gate=None):
    rows1, cols1 = len(grid1), len(grid1[0])
    rows2, cols2 = len(grid2), len(grid2[0])
    max_rows, max_cols = max(rows1, rows2), max(cols1, cols2)

    def pad_grid(grid):
        padded = []
        for r in range(max_rows):
            row = grid[r] if r < len(grid) else [pad_gate for _ in range(cols1)]
            row += [pad_gate] * (max_cols - len(row))
            padded.append(row)
        return padded

    return pad_grid(grid1), pad_grid(grid2)



class IndividualCircuit:

    #####-testing-#####
    fitness_calls = 0
    fitness_cache_hits = 0
    statevector_computes = 0

    #####-testing-#####

    def __init__(self, num_qubits: int, max_grid_layers: int):
        self.num_qubits = num_qubits
        self.max_grid_layers = max_grid_layers
        min_grid_layers = max(2, int(0.1 * max_grid_layers))
        self.grid_layers = random.randint(min_grid_layers, max_grid_layers)
        self.gene_grid = [
            [None for _ in range(self.num_qubits)]
            for _ in range(self.grid_layers)
        ]
        for layer in self.gene_grid:
            for q in range(self.num_qubits):
                if random.random() < 0.5:
                    layer[q] = Gene.random(self.num_qubits)
        self._cached_qiskit = None
        self._cached_combined_fitness = None
        self._cached_size = None
        self._cached_statevector = None
        self.was_mutated = False

    @staticmethod
    def random(num_qubits: int, max_depth: int):
        return IndividualCircuit(num_qubits, max_depth)

    def state_fidelity_fitness(self, target_qc):
        # Cache the constructed Qiskit circuit
        if not hasattr(self, "_cached_qiskit") or self._cached_qiskit is None:
            self._cached_qiskit = self.to_qiskit()

        # Cache the statevector from this circuit
        if not hasattr(self, "_cached_statevector") or self._cached_statevector is None:
            self._cached_statevector = Statevector.from_instruction(self._cached_qiskit)
            #####-testing-#####
            type(self).statevector_computes += 1
            #####-testing-#####

        # Compute the target statevector (do not cache unless target_qc is constant)
        target_sv = Statevector.from_instruction(target_qc)

        return state_fidelity(self._cached_statevector, target_sv)

    def combined_fitness(self, target_sv, alpha=0.3):
        #####-testing-#####
        type(self).fitness_calls += 1
        #####-testing-#####

        # Return cached result if available
        if hasattr(self, "_cached_combined_fitness") and self._cached_combined_fitness is not None:
            #####-testing-#####
            type(self).fitness_cache_hits += 1
            #####-testing-#####
            return self._cached_combined_fitness

        # Generate and cache circuit if not already cached
        circ = self.to_qiskit()

        # Cache statevector if missing
        if not hasattr(self, "_cached_statevector") or self._cached_statevector is None:
            self._cached_statevector = Statevector.from_instruction(circ)
            #####-testing-#####
            type(self).statevector_computes += 1
            #####-testing-#####

        # Cache size if missing
        if not hasattr(self, "_cached_size") or self._cached_size is None:
            self._cached_size = circ.size()

        fidelity = state_fidelity(self._cached_statevector, target_sv)
        result = (fidelity, self._cached_size)
        self._cached_combined_fitness = result
        return result

    def to_qiskit(self):
        if hasattr(self, '_cached_qiskit') and self._cached_qiskit is not None:
            return self._cached_qiskit
        qc = QuantumCircuit(self.num_qubits)
        for layer in self.gene_grid:
            for gene in layer:
                if gene is not None:
                    gate = gene.gate
                    q = gene.qubits
                    p = gene.params
                    if gate == 'rx':
                        qc.rx(p[0], q[0])
                    elif gate == 'rz':
                        qc.rz(p[0], q[0])
                    elif gate == 'h':
                        qc.h(q[0])
                    elif gate == 'x':
                        qc.x(q[0])
                    elif gate == 'cx':
                        qc.cx(q[0], q[1])
        self._cached_qiskit = qc
        return qc

    def old_mutate(self, mutation_rate):
        """
        Mutates a percentage of the genes in the circuit (targeting ~10%).
        Row shifting and row swapping logic should now reside in crossover functions.
        """
        total_mutations = int(0.1 * self.size())  # Target 10% of the circuit
        for _ in range(total_mutations):
            if random.random() < mutation_rate:
                # Pick a random qubit and column (i.e., gate position)
                row = random.randint(0, self.num_qubits - 1)
                col = random.randint(0, len(self.gene_grid[row]) - 1)
                current_gate = self.gene_grid[row][col]

                # Replace with a new random gene
                new_gate = Gene.random(self.num_qubits)
                while new_gate == current_gate:
                    new_gate = Gene.random(self.num_qubits)

                self.gene_grid[row][col] = new_gate
        # Invalidate all relevant caches
        self._cached_qiskit = None
        self._cached_statevector = None
        self._cached_combined_fitness = None
        self._cached_size = None
        self.was_mutated = True

    def mutate(self, mutation_rate):
        """
        Mutates a percentage of the genes in the circuit (targeting ~10% of non-empty cells).
        Representation: gene_grid[layer][qubit]
          - 'row' corresponds to a LAYER index (0 .. len(gene_grid)-1)
          - 'col' corresponds to a QUBIT index (0 .. num_qubits-1)
        """
        # Safety: if the grid is empty, nothing to mutate
        if not self.gene_grid or len(self.gene_grid) == 0:
            return

        # Optional safety: ensure each layer has num_qubits columns
        # (comment out if you're confident, but helpful during sweeps)
        # assert all(len(layer) == self.num_qubits for layer in self.gene_grid), \
        #     f"Inconsistent grid shape: layers={len(self.gene_grid)}, row_lengths={[len(l) for l in self.gene_grid]}"

        total_mutations = int(0.1 * self.size())  # Target 10% of the circuit
        for _ in range(total_mutations):
            if random.random() < mutation_rate:
                # Pick a random layer and qubit position (i.e., a cell in the grid)
                row = random.randint(0, len(self.gene_grid) - 1)  # layer index
                col = random.randint(0, self.num_qubits - 1)  # qubit index

                current_gate = self.gene_grid[row][col]

                # Replace with a new random gene (ensure it differs from the existing one)
                new_gate = Gene.random(self.num_qubits)
                while new_gate == current_gate:
                    new_gate = Gene.random(self.num_qubits)

                self.gene_grid[row][col] = new_gate

        # Invalidate all relevant caches
        self._cached_qiskit = None
        self._cached_statevector = None
        self._cached_combined_fitness = None
        self._cached_size = None
        self.was_mutated = True

    def smart_mutate(self, mutation_rate, param_sigma, dropout_rate, shuffle_prob):
        """
        Perform one of: parameter tweak, gate replacement, dropout, or layer-preserving shuffle.
        At most one mutation type is applied per gate per call.
        """
        # Layer-preserving shuffle (safe version)
        for col in range(self.max_grid_layers):
            if random.random() < shuffle_prob:
                qubit_indices = list(range(len(self.gene_grid)))  # SAFER
                random.shuffle(qubit_indices)
                for i in range(0, len(qubit_indices) - 1, 2):
                    q1, q2 = qubit_indices[i], qubit_indices[i + 1]
                    if col < len(self.gene_grid[q1]) and col < len(self.gene_grid[q2]):
                        self.gene_grid[q1][col], self.gene_grid[q2][col] = \
                            self.gene_grid[q2][col], self.gene_grid[q1][col]

        # Only apply *one* mutation per gate
        for row in range(len(self.gene_grid)):
            for col in range(len(self.gene_grid[row])):  # Safe column bounds
                gene = self.gene_grid[row][col]
                if not gene or random.random() > mutation_rate:
                    continue  # No mutation for this gate

                # Choose exactly one action
                action = random.choices(
                    ["tweak", "replace", "dropout"],
                    weights=[0.6, 0.3, 0.1],  # You can tweak these weights as desired
                    k=1
                )[0]

                if action == "tweak" and gene.params:
                    gene.params = [p + np.random.normal(0, param_sigma) for p in gene.params]
                elif action == "replace":
                    similar_gates = {
                        'rx': ['rz'],
                        'rz': ['rx'],
                        'h': ['x'],
                        'x': ['h'],
                        'cx': ['cx']
                    }
                    new_gate_type = random.choice(similar_gates.get(gene.gate, [gene.gate]))
                    new_gene = Gene(new_gate_type, gene.qubits[:], gene.params[:])
                    self.gene_grid[row][col] = new_gene
                elif action == "dropout":
                    if random.random() < dropout_rate:
                        self.gene_grid[row][col] = None

        self.was_mutated = True
        self.clear_cache()

    def column_single_point_crossover(self, other):
        g1, g2 = pad_to_same_shape(self.gene_grid, other.gene_grid)
        cols = len(g1[0])
        cut = random.randint(1, cols - 1)

        child_grid = []
        for row1, row2 in zip(g1, g2):
            new_row = row1[:cut] + row2[cut:]
            child_grid.append([g.copy() if g else None for g in new_row])

        child = IndividualCircuit(self.num_qubits, self.max_grid_layers)
        child.gene_grid = child_grid
        child.grid_layers = len(child_grid)

        # Invalidate all caches on the new child
        child.clear_cache()

        return child

    def column_multi_point_crossover(self, other, num_cuts=3):
        g1, g2 = pad_to_same_shape(self.gene_grid, other.gene_grid)
        cols = len(g1[0])
        if cols <= 1:
            return self.copy()
        num_cuts = min(num_cuts, cols - 1)
        cut_points = sorted(random.sample(range(1, cols), num_cuts))
        child_grid = [[] for _ in range(len(g1))]
        toggle = True
        last = 0
        for cp in cut_points + [cols]:
            for r in range(len(g1)):
                segment = g1[r][last:cp] if toggle else g2[r][last:cp]
                child_grid[r].extend([g.copy() if g else None for g in segment])
            toggle = not toggle
            last = cp
        child = IndividualCircuit(self.num_qubits, self.max_grid_layers)
        child.gene_grid = child_grid
        child.grid_layers = len(child_grid)
        # Invalidate all caches on the new child
        child.clear_cache()
        return child

    def blockwise_crossover(self, other):
        g1, g2 = pad_to_same_shape(self.gene_grid, other.gene_grid)
        rows, cols = len(g1), len(g1[0])
        row_cut = random.randint(1, rows - 1)
        col_cut = random.randint(1, cols - 1)
        child_grid = []
        for r in range(rows):
            new_row = []
            for c in range(cols):
                if r < row_cut and c < col_cut:
                    gene = g1[r][c]
                elif r < row_cut and c >= col_cut:
                    gene = g2[r][c]
                elif r >= row_cut and c < col_cut:
                    gene = g2[r][c]
                else:
                    gene = g1[r][c]
                new_row.append(gene.copy() if gene else None)
            child_grid.append(new_row)
        child = IndividualCircuit(self.num_qubits, self.max_grid_layers)
        child.gene_grid = child_grid
        child.grid_layers = len(child_grid)
        # Invalidate all caches on the new child
        child.clear_cache()
        return child

    def sbx_crossover(self, other, eta_c):
        """
        Simulated Binary Crossover (SBX) for circuits with 2D gene_grid.
        Only mixes genes with the same gate type, qubits, and parameter count.
        """
        triggered = False  # Track whether SBX interpolation was triggered
        child = IndividualCircuit(self.num_qubits, self.max_grid_layers)
        child.gene_grid = []

        min_grid_layers = min(len(self.gene_grid), len(other.gene_grid))


        for d in range(min_grid_layers):
            new_row = []
            for q in range(self.num_qubits):
                g1 = self.gene_grid[d][q] if d < len(self.gene_grid) else None
                g2 = other.gene_grid[d][q] if d < len(other.gene_grid) else None

                if g1 and g2 and g1.gate == g2.gate and g1.qubits == g2.qubits and len(g1.params) == len(g2.params):
                    # Do SBX crossover on parameters
                    triggered = True # ✅ actual SBX condition met
                    new_params = []
                    for p1, p2 in zip(g1.params, g2.params):
                        if random.random() <= 0.5:
                            u = random.random()
                            if u <= 0.5:
                                beta = (2 * u) ** (1 / (eta_c + 1))
                            else:
                                beta = (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                            c = 0.5 * ((p1 + p2) + beta * (p1 - p2))
                            new_params.append(c)
                        else:
                            new_params.append(random.choice([p1, p2]))
                    new_gene = Gene(g1.gate, g1.qubits[:], new_params)
                else:
                    new_gene = random.choice([g for g in [g1, g2] if g is not None]) if g1 or g2 else None

                new_row.append(new_gene)
            child.gene_grid.append(new_row)

        child.grid_layers = len(child.gene_grid)
        child.clear_cache()
        return child, triggered

    def count_gates(self):
        return sum(1 for row in self.gene_grid for g in row if g is not None)

    def structure_vs_size(self):
        qc = self.to_qiskit()
        actual_size = qc.size()
        return {
            "grid_layers": self.grid_layers,
            "actual_size": actual_size,
            "gate_count": self.count_gates(),
            "size_per_layer": actual_size / self.grid_layers if self.grid_layers else 0,
            "gate_density": self.count_gates() / (self.grid_layers * self.num_qubits)
        }

    def size(self):
        return sum(g is not None for row in self.gene_grid for g in row)

    def gate_density(self):
        if self.grid_layers == 0 or self.num_qubits == 0:
            return 0
        return self.count_gates() / (self.grid_layers * self.num_qubits)

    def copy(self):
        new = IndividualCircuit(self.num_qubits, self.max_grid_layers)
        new.gene_grid = [[g.copy() if g else None for g in row] for row in self.gene_grid]
        new.grid_layers = self.grid_layers

        # Copy the Qiskit circuit cache if it exists
        new._cached_qiskit = self._cached_qiskit

        return new

    def clear_cache(self):
        self._cached_qiskit = None
        self._cached_statevector = None
        self._cached_combined_fitness = None
        self._cached_size = None

    def __repr__(self):
        lines = []
        for i, layer in enumerate(self.gene_grid):
            layer_repr = ', '.join(str(g) if g else '-' for g in layer)
            lines.append(f"Layer {i + 1}: {layer_repr}")
        return '\n'.join(lines)
