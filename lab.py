# imports
import numpy as np
import conveniences as conv
import helpers as hlp
import one_qubit_gates as one_q
import two_qubit_gates as two_q

# qubit count to experiment with
qubit_count: int = 2

# always start with a zero base
print("\n")
psi = hlp.zeros(qubit_count)

# work from here
psi = conv.equal_superposition(psi)
psi = one_q.z_pauli(psi, 1)
psi = conv.equal_superposition(psi)