# imports
import numpy as np
import helpers as hlp

def x_pauli(state: np.ndarray, qubit_index: int, show_state: bool = True) -> np.ndarray:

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
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    if show_state:
        hlp.show_state(result, "Result after X Pauli on qubit " + str(qubit_index))
    return result

def hadamard(state: np.ndarray, qubit_index: int, show_state: bool = True) -> np.ndarray:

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
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    if show_state:
        hlp.show_state(result, "Result after Hadamard Gate on qubit " + str(qubit_index))
    return result

def z_pauli(state: np.ndarray, qubit_index: int, show_state: bool = True) -> np.ndarray:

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
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    if show_state:
        hlp.show_state(result, "Result after Z Pauli on qubit " + str(qubit_index))
    return result

def ry(state: np.ndarray, qubit_index: int, theta: float, show_state: bool = True) -> np.ndarray:

    # get qubits
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct trig-based array
    cos: float = np.cos(theta / 2)
    sin: float = np.sin(theta / 2)

    gate: np.ndarray = np.array([
        [cos, -sin],
        [sin, cos]],
        dtype=np.complex128
    )

    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    if show_state:
        hlp.show_state(result, "Result after Y Rotation on qubit " + str(qubit_index))
    return result

def s_gate(state: np.ndarray, qubit_index: int, show_state: bool = True) -> np.ndarray:

    # get qubits and validate index
    qubit_count: int = hlp.n_qubits(state)
    if not hlp.valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [1, 0],
        [0, 1j]
    ], dtype=np.complex128)

    # show gate, state, get and return result
    result = hlp.embed_1q(gate, qubit_index, qubit_count) @ state
    if show_state:
        hlp.show_state(result, "Result after S Gate on qubit " + str(qubit_index))
    return result