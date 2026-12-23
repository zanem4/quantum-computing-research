import numpy as np
import matplotlib.pyplot as plt

def coerce_state(state: np.ndarray) -> np.ndarray:
    if state.ndim == 2:
        raise ValueError("State must be a 1D array")
    return state

def n_qubits(state: np.ndarray) -> int:

    # coerce before size calculation
    coerce_state(state)

    # check if dimension is a power of 2
    dim: int = state.shape[0]
    if dim == 0 or dim & (dim - 1):
        raise ValueError("State must be a power of 2")
    return dim.bit_length() - 1

def embed_1q(gate: np.ndarray, qubit_index: int, qubit_count: int) -> np.ndarray:

    # base seed
    op: np.ndarray = np.array([[1.0]], dtype=np.complex128)

    # iterate through qubit count and inject 1-qubit logic gate at index, else tensor with identity matrix
    for i in range(qubit_count):
        if i == qubit_index:
            op = np.kron(op, gate)
        else:
            op = np.kron(op, identity(1))

    return op

def valid_index(qubit_index: int, qubit_count: int) -> bool:
    return 0 <= qubit_index < qubit_count

def zeros(n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("Number of qubits must be at least 1")
    state: np.ndarray = np.zeros(2**n, dtype=np.complex128)
    state[0] = 1
    show_state(state, "Initial State")
    return state

def probs(state: np.ndarray) -> np.ndarray:
    return np.abs(state)**2

def basis_labels(n: int) -> list[str]:
    return [bin(i)[2:].zfill(n) for i in range(2**n)]

def identity(n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("Number of qubits must be at least 1")
    return np.eye(2**n, dtype=np.complex128)

def show_state(state: np.ndarray, title: str = "") -> None:
    n = n_qubits(state)
    labels = basis_labels(n)
    p = probs(state)

    if title:
        print(title)

    for label, amp, prob in zip(labels, state, p):
        # width 15 fits '-0.0000+0.0000j'; pad so '-' and 'j' don't shift p=
        amp_str = f"{amp:.4f}"
        print(f"  |{label}>  amp= {amp_str:>15}  p= {prob:.4f}")
    print("\n")

def show_op(op: np.ndarray, title: str = "") -> None:
    if title:
        print(title)
    with np.printoptions(precision=4, suppress=True, linewidth=120):
        print(op)

def numpy_prints(history: list[np.ndarray], qubit_count: int) -> None:

    # header: one column per basis state
    labels = basis_labels(qubit_count)
    print("run  " + "  ".join(f"{lab:>6}" for lab in labels))

    for i, p in enumerate(history, 1):
        print(f"{i:3d}  " + "  ".join(f"{x:6.3f}" for x in p))

def plot_history(history: list[np.ndarray], qubit_count: int) -> None:

    # stack runs as rows: shape (n_runs, 2**qubit_count)
    H = np.vstack(history)
    labels = basis_labels(qubit_count)
    eps = 1e-12  # treat numerical dust as zero

    # one line per basis state; skip states that stay ~0
    plt.figure(figsize=(10, 6))
    for j, lab in enumerate(labels):
        series = H[:, j]
        if np.any(series > eps):
            plt.plot(range(1, len(history) + 1), series, label=lab, marker='.')

    plt.xlabel("Run")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.title("Probability of Each Basis State")
    plt.legend()
    plt.show()