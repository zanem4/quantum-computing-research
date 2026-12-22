# imports
import numpy as np
from quantum_helpers import n_qubits, valid_index, embed_1q

def x_pauli(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = n_qubits(state)
    if not valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [0, 1],
        [1, 0]
    ], dtype=np.complex128)
    return embed_1q(gate, qubit_index, qubit_count) @ state

def hadamard(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = n_qubits(state)
    if not valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [1, 1],
        [1, -1]
    ], dtype=np.complex128) / np.sqrt(2)
    return embed_1q(gate, qubit_index, qubit_count) @ state

def z_gate(state: np.ndarray, qubit_index: int) -> np.ndarray:

    # get number of qubits (self coerces)
    qubit_count: int = n_qubits(state)
    if not valid_index(qubit_index, qubit_count):
        raise ValueError("Qubit index out of range")

    # construct gate and apply at index
    gate: np.ndarray = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.complex128)
    return embed_1q(gate, qubit_index, qubit_count) @ state