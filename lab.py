# imports
import numpy as np
import conveniences as conv
import helpers as hlp
import one_qubit_gates as one_q
import two_qubit_gates as two_q

# qubit count to experiment with
qubit_count: int = 4

# always start with a zero base
print("\n")
psi: np.ndarray = hlp.zeros(qubit_count)

# history (if needed)
history: list[np.ndarray] = []
n_runs: int = 20

# work from here

# superposition 0 and 1
psi = one_q.hadamard(
    state = psi,
    qubit_index = 0,
    show_state = True
)
psi = one_q.hadamard(
    state = psi,
    qubit_index = 1,
    show_state = True
)

# 90 degree flip of qubit 1
psi = one_q.s_gate(
    state = psi,
    qubit_index = 1,
    show_state = True
)

# apply hadamard again to convert to computational basis
psi = one_q.hadamard(
    state = psi,
    qubit_index = 1,
    show_state = True
)
psi = one_q.hadamard(
    state = psi,
    qubit_index = 0,
    show_state = True
)

# compare values in C (double CNOT)
# if C = 0, then phases are the same
# if C = 1, then phases are different
psi = two_q.cnot(
    state = psi,
    control_idx = 0,
    target_idx = 2,
    show_state = True
)
psi = two_q.cnot(
    state = psi,
    control_idx = 1,
    target_idx = 2,
    show_state = True
)

# transfer to output D
# if C = 0, then D = 0
# if C = 1, then D = 1
psi = two_q.cnot(
    state = psi,
    control_idx = 2,
    target_idx = 3,
    show_state = True
)