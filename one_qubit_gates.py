# imports
import numpy as np
import helpers as hlp

def x_pauli(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [0, 1],
        [1, 0]
    ], dtype=np.complex128)

    # show gate, state, get and return result
    hlp.show_op(gate, "X Pauli")
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    hlp.show_state(result, "Result after X Pauli")
    return result

def hadamard(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [1, 1],
        [1, -1]
    ], dtype=np.complex128) / np.sqrt(2)

    # show state, get and return result
    hlp.show_op(gate, "Hadamard Gate")
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    hlp.show_state(result, "Result after Hadamard Gate")
    return result

def z_pauli(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.complex128)

    # show gate, state, get and return result
    hlp.show_op(gate, "Z Pauli")
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    hlp.show_state(result, "Result after Z Pauli")
    return result