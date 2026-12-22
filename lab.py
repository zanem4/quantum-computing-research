# imports
import numpy as np

# import helpers and gates
import conveniences as conv
import helpers as hlp
import one_qubit_gates as one_q
import two_qubit_gates as two_q

qubit_count: int = 3

# always start with a zeros
psi = hlp.zeros(qubit_count)

# work from here
psi = conv.equal_superposition(psi)
psi = one_q.x_pauli(psi, 0)