import random
import math

GATE_SET = ['rx', 'rz', 'h', 'x', 'cx']

GATE_PROPERTIES = {
    'rx': {'num_qubits': 1, 'param': True, 'param_range': (0, 2 * math.pi)},
    'rz': {'num_qubits': 1, 'param': True, 'param_range': (0, 2 * math.pi)},
    'h':  {'num_qubits': 1, 'param': False},
    'x':  {'num_qubits': 1, 'param': False},
    'cx': {'num_qubits': 2, 'param': False},
}


class Gene:
    def __init__(self, gate: str, qubits: list[int], params: list[float] = None):
        self.gate = gate  # str: gate name like 'rx', 'cx', etc.
        self.qubits = qubits  # list[int]: which qubit(s) the gate acts on
        self.params = params or []  # list[float]: parameters (e.g. angle)

    @staticmethod
    def random(num_qubits: int):
        gate = random.choice(GATE_SET)
        props = GATE_PROPERTIES[gate]

        if props['num_qubits'] == 1:
            qubits = [random.randint(0, num_qubits - 1)]
        elif props['num_qubits'] == 2:
            qubits = random.sample(range(num_qubits), 2)

        if props.get('param'):
            param_range = props['param_range']
            params = [random.uniform(*param_range)]
        else:
            params = []

        return Gene(gate, qubits, params)

    def mutate(self, num_qubits):
        # Inside Gene.mutate()
        #print(f"Before: {self}")
        mutation_type = random.choice(['gate', 'qubits', 'params'])

        if mutation_type == 'gate':
            new_gene = Gene.random(num_qubits)
            self.gate = new_gene.gate
            self.qubits = new_gene.qubits
            self.params = new_gene.params

        elif mutation_type == 'qubits':
            gate_props = GATE_PROPERTIES[self.gate]
            if gate_props['num_qubits'] == 1:
                self.qubits = [random.randint(0, num_qubits - 1)]
            else:
                self.qubits = random.sample(range(num_qubits), 2)

        elif mutation_type == 'params':
            gate_props = GATE_PROPERTIES[self.gate]
            if gate_props.get('param'):
                self.params = [random.uniform(*gate_props['param_range'])]
        # mutation logic...
        #print(f"After: {self}")

    def copy(self):
        return Gene(self.gate, self.qubits[:], self.params[:])

    def __repr__(self):
        return f"{self.gate.upper()} on {self.qubits} with {self.params}"