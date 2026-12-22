import numpy as np
from one_qubit_gates import x_pauli, hadamard, z_gate
from quantum_helpers import zeros, probs, basis_labels

n_qubits: int = 4

psi: np.ndarray = zeros(n_qubits)
psi = hadamard(psi, 0)

print(basis_labels(n_qubits))
print(probs(psi))