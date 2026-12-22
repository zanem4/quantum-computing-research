import numpy as np

# gate applied per qubit
def x_pauli(state: np.ndarray) -> np.ndarray:

    # attempt to coerce before applying gate
    state = coerce_state(state)
    gate: np.ndarray = np.array([
        [0, 1],
        [1, 0]
    ])
    return gate @ state

def hadamard(state: np.ndarray) -> np.ndarray:
    gate: np.ndarray = np.array([
        [1, 1],
        [1, -1]
    ]) / np.sqrt(2)
    return gate @ state

def z_gate(state: np.ndarray) -> np.ndarray:
    gate: np.ndarray = np.array([
        [1, 0],
        [0, -1]
    ])
    return gate @ state

def coerce_state(state: np.ndarray) -> np.ndarray:
    if state.shape[1] > state.shape[0]:
        state = state.T
    return state