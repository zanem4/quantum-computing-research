# conveniences

import numpy as np
import helpers as hlp
import one_qubit_gates as one_q
import two_qubit_gates as two_q

def equal_superposition(state: np.ndarray) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = hlp.n_qubits(state)
    for i in range(qubit_count):
        state = one_q.hadamard(state, i)
    return state