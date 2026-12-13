import math

import pytest

from gene import GATE_PROPERTIES, GATE_SET, Gene

NUM_QUBITS = 4


def assert_valid(gene, num_qubits=NUM_QUBITS):
    """A gene is valid if its gate, qubits and parameters match the gate's definition."""
    assert gene.gate in GATE_SET
    props = GATE_PROPERTIES[gene.gate]
    assert len(gene.qubits) == props["num_qubits"]
    assert all(0 <= q < num_qubits for q in gene.qubits)
    assert len(set(gene.qubits)) == len(gene.qubits), "a two-qubit gate needs two different qubits"
    if props.get("param"):
        low, high = props["param_range"]
        assert len(gene.params) == 1
        assert low <= gene.params[0] <= high
    else:
        assert gene.params == []


def test_random_genes_are_valid():
    for _ in range(500):
        assert_valid(Gene.random(NUM_QUBITS))


def test_random_genes_cover_every_gate_type():
    seen = {Gene.random(NUM_QUBITS).gate for _ in range(500)}
    assert seen == set(GATE_SET)


def test_rotation_angles_stay_within_zero_to_two_pi():
    angles = [g.params[0] for g in (Gene.random(NUM_QUBITS) for _ in range(500)) if g.params]
    assert angles
    assert all(0 <= a <= 2 * math.pi for a in angles)


@pytest.mark.parametrize("gate", GATE_SET)
def test_mutation_keeps_every_gate_type_valid(gate):
    for _ in range(200):
        props = GATE_PROPERTIES[gate]
        qubits = [0, 1] if props["num_qubits"] == 2 else [0]
        params = [1.0] if props.get("param") else []
        gene = Gene(gate, qubits, params)
        gene.mutate(NUM_QUBITS)
        assert_valid(gene)


def test_copy_is_independent_of_the_original():
    original = Gene("rx", [1], [0.5])
    clone = original.copy()
    clone.qubits[0] = 3
    clone.params[0] = 2.0
    assert original.qubits == [1]
    assert original.params == [0.5]


def test_repr_names_the_gate():
    assert repr(Gene("cx", [0, 2])).startswith("CX on [0, 2]")
