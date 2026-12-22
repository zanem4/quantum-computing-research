# Quantum

Small NumPy experiments with single-qubit states and gates.

A qubit state is a 2-vector of amplitudes. Measurement probabilities are the squared magnitudes of those amplitudes (`|ψ|²`).

## Contents

| File | What it does |
| --- | --- |
| `quantum1.py` | Builds `H`, `X`, and `Z`, starts from `[√0.8, √0.2]`, and prints amplitudes/probabilities after one and two `X` gates. |
| `quantum_gates.py` | Gate helpers: `x_pauli`, `hadamard`, `z_gate`. `x_pauli` also runs `coerce_state` (row → column if needed). |

## Requirements

- Python 3
- [NumPy](https://numpy.org/)

```bash
pip install numpy
```

## Run

```bash
python quantum1.py
```

## License

Personal / unlicensed unless noted otherwise.
