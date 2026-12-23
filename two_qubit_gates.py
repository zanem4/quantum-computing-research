# imports
import numpy as np
import helpers as hlp

def cnot(state: np.ndarray, control_idx: int, target_idx: int, show_state: bool = True) -> np.ndarray:
    
    # get number of qubits & validate control and target
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(control_idx, qubit_count) or not hlp.valid_index(target_idx, qubit_count):
        raise ValueError("Invalid qubit index")
    if control_idx == target_idx:
        raise ValueError("Control and target qubits cannot be the same")

    # construct base identity matrix
    seed: np.ndarray = hlp.identity(qubit_count)

    # create masks with a single 1 at the control and target qubit positions.
    # eg control bit = 1 - mask = (0100). bit = 2 - mask = (0010)
    control_mask: int = 1 << (qubit_count - 1 - control_idx)
    target_mask: int = 1 << (qubit_count - 1 - target_idx)

    # iterate through rows of seed
    for i in range(len(seed)):

        # AND checks whether the control bit is 1 and the target bit is 0. require target = 0 to avoid swapping twice.
        # bitwise and to check if bitstring of row idx matches bitsring of control and not target mask
        if (i & control_mask) and not (i & target_mask):

            # flip the target bit in the row index to obtain the partner row index.
            j: int = i ^ target_mask

            # swap rows
            seed[[i, j]] = seed[[j, i]]

    # show gate, state, get and return result
    result = seed @ state
    if show_state:
        hlp.show_state(result, "Result after CNOT to control qubit " + str(control_idx) + " and target qubit " + str(target_idx))
    return result

def ctrl_ry(state: np.ndarray, control_idx: int, target_idx: int, theta: float, show_state: bool = True) -> np.ndarray:

    # get and validate qubit count and inputs
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(control_idx, qubit_count) or not hlp.valid_index(target_idx, qubit_count):
        raise ValueError("Qubit index out of range")
    if control_idx == target_idx:
        raise ValueError("Control and target qubits cannot be the same")

    seed: np.ndarray = hlp.identity(qubit_count)
    control_mask: int = 1 << (qubit_count - 1 - control_idx)
    target_mask: int = 1 << (qubit_count - 1 - target_idx)

    # construct trig items
    cos: float = np.cos(theta / 2)
    sin: float = np.sin(theta / 2)

    # bitwise operations (like in CNOT) to identify the correct bits to apply to
    for i in range(len(seed)):

        # flip only once ('not' to prevent double flip)
        if (i & control_mask) and not (i & target_mask):

            # get correpsonding bit
            j: int = i ^ target_mask

            # apply RY
            seed[i, i] = cos
            seed[i, j] = -sin
            seed[j, i] = sin
            seed[j, j] = cos

    result = seed @ state
    if show_state:
        hlp.show_state(result, "Result after controlled Y rotation on qubit " + str(control_idx) + " and target qubit " + str(target_idx))
    return result