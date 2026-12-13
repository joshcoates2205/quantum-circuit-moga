# Quantum circuit synthesis with a multi-objective genetic algorithm

[![tests](https://github.com/<your-username>/quantum-circuit-moga/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/quantum-circuit-moga/actions/workflows/tests.yml)

A custom evolutionary framework that automatically designs quantum circuits. Given a target circuit, it evolves a population of candidate circuits that reproduce the target's output state with **high fidelity** while using **as few gates as possible**, balancing the two with NSGA-II.

Built in Python with Qiskit for my BSc Computer Science dissertation at the University of Exeter (2026): *Multi-Objective Optimisation of a Quantum Circuit using a Genetic Algorithm*.

![Target circuit (88 gates) compared with an evolved circuit (17 gates, fidelity 0.878)](figures/target_vs_best.png)

*Example run (seed 70000): a 4-qubit target circuit with 88 gates and depth 36 is approximated by an evolved circuit with 17 gates and depth 9, at a state fidelity of 0.878.*

## Why this problem

Today's quantum hardware is noisy: every extra gate adds error, so useful programs must compile to short, shallow circuits. Designing them by hand is slow, and the search space grows exponentially with qubits and depth. Many different gate sequences produce the same output, so naive search accumulates redundant gates ("bloat"). This project treats circuit design as a search problem with two competing goals:

1. **Maximise state fidelity**: F = |⟨ψ_target | ψ_candidate⟩|², from exact statevector simulation.
2. **Minimise circuit size**: total gate count.

## How it works

| Part | Approach |
| --- | --- |
| Representation | A time-layered **gene grid**: a 2D array of layers × qubits, where each cell is empty or holds a gate (type, qubits, angle). The grid makes structural crossover and mutation natural. |
| Gate set | Rx(θ), Rz(θ), H, X, CX |
| Selection | **NSGA-II**: non-dominated sorting plus crowding distance, keeping a diverse Pareto front of fidelity–size trade-offs. Elites must also pass a fidelity threshold that rises over the run. |
| Parent selection | Fidelity-gated roulette wheel, biased towards smaller circuits |
| Crossover | Column single-point, column multi-point and 2D block-wise structural crossover early on; **simulated binary crossover (SBX)** on gate angles, phased in from generation 100 to refine converged solutions |
| Mutation | In-place gate replacement on a fraction of the circuit, so mutation explores without inflating size |
| Hybrid local search | Near-elite individuals get small targeted moves (angle tweaks, similar-gate swaps, dropout of non-contributing gates, shuffles) and rejoin the population only if fidelity improves without excessive growth |
| Diversity | Fresh random individuals replace the bottom 5% each generation; the best-so-far is always kept |
| Efficiency | Compiled circuits, statevectors and fitness values are cached per individual, so unchanged circuits are never re-simulated |

## Results

From the dissertation's experiments on 4-qubit targets (depth budget 40 layers):

- **Two-stage tuning.** 144 hyperparameter configurations were screened over 4 seeds each, then 6 shortlisted configurations were run over 10 seeds at a larger budget (population 200, 200 generations). The most reliable setting was 15 elites, gate mutation rate 0.40, mutation probability 0.45 and crossover probability 0.40.
- **Fidelity.** Across 40 seeded runs of that setting, the best runs reached about **0.94** state fidelity. Mean best fidelity rose from about 0.32 in early generations to about 0.69 by generation 200.
- **Compactness.** Evolved circuits were consistently far smaller than their targets, and the fidelity–size Pareto front showed diminishing returns beyond about 8 gates.
- **Main limitation.** Outcomes are sensitive to random initialisation: early progress strongly predicts the final result, and some runs stall in lower-fidelity regions.

### Example run (seed 70000)

| Fidelity over generations | Fidelity against size, final population |
| --- | --- |
| ![Best, mean and worst fidelity over 200 generations](figures/convergence_fidelity.png) | ![Pareto front of fidelity against gate count](figures/pareto_front.png) |

![Smallest, mean and largest circuit size over 200 generations](figures/circuit_size.png)

Mean circuit size drops from about 28 gates to about 12 within the first few generations and stays compact, while the best fidelity climbs steadily to 0.878.

## Getting started

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-username>/quantum-circuit-moga.git
cd quantum-circuit-moga
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
python moga.py
```

The script generates a random 4-qubit target circuit, evolves a population against it, prints progress each generation, and then shows plots of fidelity, circuit size, hybrid local search performance, and the target and best circuits side by side.

A full run (population 200, 200 generations) takes a while. For a quick test, lower `pop_size` and `num_generations` at the top of `src/moga.py`.

## Tests

The test suite checks the core building blocks with `pytest`:

- **Genes:** every random or mutated gate is valid (right number of distinct qubits, angles in range); copies are independent.
- **Circuits:** grid shape, conversion to Qiskit, fidelity of a circuit against its own state is 1, fidelity always in [0, 1], caching, and cache invalidation after mutation.
- **Operators:** all four crossovers and both mutation operators always produce valid circuits, and structural crossover copies genes instead of sharing them with the parents.
- **NSGA-II:** dominance, non-dominated sorting (fronts are correct, complete and internally non-dominated) and crowding distance, including a hand-calculated case.

```bash
pip install pytest
pytest -v
```

Tests are seeded, and run automatically on every push with GitHub Actions on Python 3.10 and 3.12.

One test is marked as an expected failure: it documents a known issue in how `moga.py` encodes the size objective (see Known issues).

### Settings

All settings are at the top of `src/moga.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `num_qubits` | 4 | Qubits in the target and candidate circuits |
| `max_grid_layers` | 40 | Depth budget of the gene grid |
| `pop_size`, `num_generations` | 200, 200 | Population size and run length |
| `elite_count` | 15 | Elites kept each generation |
| `gates_mutated_rate`, `mutation_rate` | 0.35, 0.3 | Chance each targeted gate is replaced, and chance a child is mutated at all |
| `crossover_rate` | 0.7 | Chance a child comes from crossover, not cloning |
| `sbx_start_gen` … `sbx_prob_end` | 100–200, 0.3 → 0.9 | SBX schedule |
| `n_hls`, `smart_*` | 10, … | Hybrid local search settings |

The defaults are the development settings. To reproduce the dissertation's chosen configuration, set `elite_count = 15`, `gates_mutated_rate = 0.40`, `mutation_rate = 0.45` and `crossover_rate = 0.40`.

## Project structure

```
src/
  gene.py         A single gate: type, qubits, angle; random creation and mutation
  individual.py   A candidate circuit: gene grid, Qiskit conversion, cached fitness,
                  mutation, smart mutation and the four crossover operators
  nsga2.py        NSGA-II building blocks: dominance, non-dominated sorting, crowding distance
  moga.py         The genetic algorithm: selection, hybrid local search, the generation loop
                  and plots
tests/            pytest suite for genes, circuits, operators and NSGA-II
figures/          Results from an example run (seed 70000)
.github/          GitHub Actions workflow that runs the tests on every push
```

## Known issues

- **Size objective direction.** `moga.py` passes size to NSGA-II as `1 - size/max_size + 1`, where a larger value means a smaller circuit, but `dominates()` minimises the second objective. At equal fidelity this makes the Pareto sort prefer the larger circuit. Size-biased parent selection and gate dropout still push circuits smaller, which is consistent with the compression seen in the results. The fix is to pass `size / max_size` directly; `tests/test_nsga2.py::test_smaller_circuit_wins_at_equal_fidelity` will start passing once it is fixed.
- **Local search pool.** Successful hybrid local search individuals are added to `hls_population`, which is never reset, so earlier successes rejoin selection every generation.

## Future work

- Reduce sensitivity to initialisation with guided initial populations or pruning weak individuals early
- Adaptive operator scheduling, and ablation studies that isolate each operator's effect
- Larger qubit counts and alternative gate sets
- A command-line interface with seeding and logging built in

The seeded experiment runner used for the two-stage study is not included in this repository yet.

## Author

Joshua Coates, BSc Computer Science, University of Exeter

## Licence

MIT. See [LICENSE](LICENSE).
