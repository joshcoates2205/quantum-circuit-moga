import pytest
from qiskit.quantum_info import Statevector

from individual import IndividualCircuit
from test_gene import assert_valid

NUM_QUBITS = 4
MAX_LAYERS = 12


def make(n=NUM_QUBITS, layers=MAX_LAYERS):
    return IndividualCircuit(n, layers)


def assert_valid_grid(ind, num_qubits=NUM_QUBITS):
    """Every layer has one cell per qubit, and every non-empty cell holds a valid gene."""
    assert len(ind.gene_grid) >= 1
    for layer in ind.gene_grid:
        assert len(layer) == num_qubits
        for gene in layer:
            if gene is not None:
                assert_valid(gene, num_qubits)


def own_statevector(ind):
    return Statevector.from_instruction(ind.to_qiskit())


# --- Construction and conversion -------------------------------------------------

def test_random_circuit_has_valid_grid_within_layer_bounds():
    for _ in range(50):
        ind = make()
        assert_valid_grid(ind)
        assert max(2, int(0.1 * MAX_LAYERS)) <= len(ind.gene_grid) <= MAX_LAYERS


def test_qiskit_circuit_has_one_instruction_per_gene():
    for _ in range(20):
        ind = make()
        assert ind.to_qiskit().size() == ind.size() == ind.count_gates()
        assert ind.to_qiskit().num_qubits == NUM_QUBITS


def test_size_and_gate_density_agree():
    ind = make()
    expected = ind.count_gates() / (ind.grid_layers * NUM_QUBITS)
    assert ind.gate_density() == pytest.approx(expected)
    assert 0 <= ind.gate_density() <= 1


# --- Fitness ---------------------------------------------------------------------

def test_circuit_has_fidelity_one_against_its_own_state():
    for _ in range(10):
        ind = make()
        fidelity, size = ind.combined_fitness(own_statevector(ind))
        assert fidelity == pytest.approx(1.0)
        assert size == ind.size()


def test_fidelity_is_always_between_zero_and_one():
    target = make()
    target_sv = own_statevector(target)
    for _ in range(30):
        fidelity, _ = make().combined_fitness(target_sv)
        assert 0.0 <= fidelity <= 1.0 + 1e-9


def test_fitness_is_cached_until_the_circuit_changes():
    ind = make()
    target_sv = own_statevector(make())
    hits_before = IndividualCircuit.fitness_cache_hits
    first = ind.combined_fitness(target_sv)
    second = ind.combined_fitness(target_sv)
    assert first == second
    assert IndividualCircuit.fitness_cache_hits == hits_before + 1


def test_mutation_clears_the_caches():
    ind = make(layers=30)
    ind.combined_fitness(own_statevector(ind))
    ind.mutate(mutation_rate=1.0)
    assert ind.was_mutated
    assert ind._cached_combined_fitness is None
    assert ind._cached_statevector is None
    assert ind._cached_qiskit is None


# --- Mutation operators ----------------------------------------------------------

def test_mutation_never_changes_the_grid_shape():
    for _ in range(30):
        ind = make(layers=30)
        shape = (len(ind.gene_grid), [len(layer) for layer in ind.gene_grid])
        ind.mutate(mutation_rate=1.0)
        assert (len(ind.gene_grid), [len(layer) for layer in ind.gene_grid]) == shape
        assert_valid_grid(ind)


def test_smart_mutation_keeps_the_grid_valid():
    for _ in range(30):
        ind = make()
        layers = len(ind.gene_grid)
        ind.smart_mutate(mutation_rate=1.0, param_sigma=0.1, dropout_rate=0.5, shuffle_prob=0.5)
        assert len(ind.gene_grid) == layers
        assert_valid_grid_allowing_drifted_angles(ind)
        assert ind.was_mutated


def assert_valid_grid_allowing_drifted_angles(ind):
    """Smart mutation tweaks angles with Gaussian noise, so they may leave [0, 2pi)."""
    for layer in ind.gene_grid:
        assert len(layer) == NUM_QUBITS
        for gene in layer:
            if gene is not None:
                assert gene.gate in {"rx", "rz", "h", "x", "cx"}
                assert all(0 <= q < NUM_QUBITS for q in gene.qubits)


def test_smart_mutation_dropout_never_adds_gates():
    for _ in range(30):
        ind = make()
        before = ind.size()
        ind.smart_mutate(mutation_rate=1.0, param_sigma=0.0, dropout_rate=1.0, shuffle_prob=0.0)
        assert ind.size() <= before


# --- Crossover operators ---------------------------------------------------------

CROSSOVERS = [
    ("column_single_point", lambda a, b: a.column_single_point_crossover(b)),
    ("column_multi_point", lambda a, b: a.column_multi_point_crossover(b)),
    ("blockwise", lambda a, b: a.blockwise_crossover(b)),
    ("sbx", lambda a, b: a.sbx_crossover(b, eta_c=10)[0]),
]


@pytest.mark.parametrize("name,crossover", CROSSOVERS, ids=[c[0] for c in CROSSOVERS])
def test_crossover_child_is_a_valid_circuit(name, crossover):
    for _ in range(30):
        a, b = make(), make()
        child = crossover(a, b)
        assert_valid_grid_allowing_drifted_angles(child)
        assert child.grid_layers == len(child.gene_grid)
        assert 0.0 <= child.combined_fitness(own_statevector(a))[0] <= 1.0 + 1e-9


@pytest.mark.parametrize("name,crossover", CROSSOVERS[:3], ids=[c[0] for c in CROSSOVERS[:3]])
def test_structural_crossover_copies_genes_instead_of_sharing_them(name, crossover):
    a, b = make(), make()
    parent_ids = {id(g) for p in (a, b) for layer in p.gene_grid for g in layer if g is not None}
    child = crossover(a, b)
    child_ids = {id(g) for layer in child.gene_grid for g in layer if g is not None}
    assert parent_ids.isdisjoint(child_ids), "mutating a child must not change its parents"


def test_structural_crossover_keeps_the_longer_parents_depth():
    a, b = make(layers=12), make(layers=12)
    child = a.blockwise_crossover(b)
    assert len(child.gene_grid) == max(len(a.gene_grid), len(b.gene_grid))


def test_sbx_child_has_the_shorter_parents_depth():
    a, b = make(), make()
    child, _ = a.sbx_crossover(b, eta_c=10)
    assert len(child.gene_grid) == min(len(a.gene_grid), len(b.gene_grid))


def test_sbx_between_identical_parents_keeps_their_gates():
    a = make()
    b = a.copy()
    child, triggered = a.sbx_crossover(b, eta_c=10)
    assert [[g.gate if g else None for g in row] for row in child.gene_grid] == \
           [[g.gate if g else None for g in row] for row in a.gene_grid]
    if a.size():
        assert triggered


# --- Copying ---------------------------------------------------------------------

def test_copy_is_a_deep_copy_of_the_grid():
    a = make()
    before = repr(a)
    b = a.copy()
    for row in b.gene_grid:
        for i, gene in enumerate(row):
            if gene is not None:
                gene.params.append(99.0)
                row[i] = None
    assert repr(a) == before, "changing a copy must not change the original"
