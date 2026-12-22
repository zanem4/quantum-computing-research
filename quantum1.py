import numpy as np
from quantum_gates import x_pauli, hadamard, z_gate
from quantum_helpers import zeros, probs, basis_labels
psi = zeros(2)
assert np.allclose(psi, [1, 0, 0, 0])
assert list(basis_labels(2)) == ["00", "01", "10", "11"]
assert np.allclose(probs(psi), [1, 0, 0, 0])
print("ok", x_pauli(psi, 0), x_pauli(psi, 1))