# Streamlit dashboard for the NumPy quantum simulator (see lab.py)

import numpy as np
import streamlit as st
import helpers as hlp
import one_qubit_gates as one_q
import two_qubit_gates as two_q

# page chrome
st.set_page_config(page_title="Quantum Lab", layout="wide")

# gate catalog used by the palette and circuit runner
ONE_Q = {
    "H": "Hadamard",
    "X": "Pauli X",
    "Z": "Pauli Z",
    "S": "S phase",
    "Ry": "Y rotation",
}
TWO_Q = {
    "CNOT": "CNOT",
    "CRy": "Ctrl Ry",
}

# circuit CSS: wires as rows, gates as boxed slots
CIRCUIT_CSS = """
<style>
.q-wrap { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; overflow-x: auto; overflow-y: visible; }
.q-row { display: flex; align-items: center; height: 44px; overflow: visible; }
.q-lab { width: 42px; color: #9aa4b2; font-size: 13px; }
.q-slot { width: 54px; height: 34px; display: flex; align-items: center; justify-content: center;
          position: relative; }
.q-slot:before { content: ""; position: absolute; left: 0; right: 0; top: 50%;
                 border-top: 2px solid #5b6573; z-index: 0; }
.q-box { z-index: 1; min-width: 28px; height: 28px; padding: 0 6px; border-radius: 4px;
         background: #1f6feb; color: white; font-size: 12px; font-weight: 700;
         display: flex; align-items: center; justify-content: center; }
.q-ctrl { z-index: 1; width: 12px; height: 12px; border-radius: 50%; background: #e6edf3; }
.q-tgt { z-index: 1; width: 22px; height: 22px; border-radius: 50%; border: 2px solid #e6edf3;
         color: #e6edf3; display: flex; align-items: center; justify-content: center; font-size: 16px; }
.q-join { position: absolute; width: 2px; background: #e6edf3; z-index: 0; }
</style>
"""


def zero_state(n: int) -> np.ndarray:
    # |0...0> without helpers.zeros() stdout prints
    psi = np.zeros(2 ** n, dtype=np.complex128)
    psi[0] = 1.0
    return psi


def apply_op(psi: np.ndarray, op: dict) -> np.ndarray:
    # dispatch one circuit column onto the statevector
    kind = op["kind"]
    if kind == "H":
        return one_q.hadamard(psi, op["q"], show_state=False)
    if kind == "X":
        return one_q.x_pauli(psi, op["q"], show_state=False)
    if kind == "Z":
        return one_q.z_pauli(psi, op["q"], show_state=False)
    if kind == "S":
        return one_q.s_gate(psi, op["q"], show_state=False)
    if kind == "Ry":
        return one_q.ry(psi, op["q"], op["theta"], show_state=False)
    if kind == "CNOT":
        return two_q.cnot(psi, op["c"], op["t"], show_state=False)
    if kind == "CRy":
        return two_q.ctrl_ry(psi, op["c"], op["t"], op["theta"], show_state=False)
    raise ValueError(f"Unknown gate {kind}")


def run_circuit(n: int, init_bits: list[int], ops: list[dict]) -> np.ndarray:
    # prepare |b0 b1 ...> then replay every placed gate
    psi = zero_state(n)
    for i, bit in enumerate(init_bits):
        if bit:
            psi = one_q.x_pauli(psi, i, show_state=False)
    for op in ops:
        psi = apply_op(psi, op)
    return psi


def fmt_amp(z: complex) -> str:
    # compact a+bi text for the state table
    return f"{z.real:.4f}{z.imag:+.4f}j"


def circuit_html(n: int, ops: list[dict]) -> str:
    # one column per operation so multi-qubit gates line up
    cols = max(len(ops), 1)
    rows = []
    for q in range(n):
        cells = [f'<div class="q-lab">q{q}</div>']
        for op in ops:
            kind = op["kind"]
            inner = ""
            join = ""
            if kind in ONE_Q and op["q"] == q:
                label = kind if kind != "Ry" else "Ry"
                inner = f'<div class="q-box">{label}</div>'
            elif kind in TWO_Q:
                c, t = op["c"], op["t"]
                lo, hi = min(c, t), max(c, t)
                # vertical connector spanning control/target rows
                if q == lo:
                    join = f'<div class="q-join" style="top:50%; height:{44 * (hi - lo)}px;"></div>'
                if q == c:
                    inner = '<div class="q-ctrl"></div>'
                elif q == t:
                    mark = "⊕" if kind == "CNOT" else "Ry"
                    inner = f'<div class="q-tgt">{mark}</div>'
            cells.append(f'<div class="q-slot">{join}{inner}</div>')
        if not ops:
            cells.append('<div class="q-slot"></div>')
        rows.append('<div class="q-row">' + "".join(cells) + "</div>")
    return CIRCUIT_CSS + '<div class="q-wrap">' + "".join(rows) + "</div>"


def init_session() -> None:
    # persist circuit edits across Streamlit reruns
    if "n_qubits" not in st.session_state:
        st.session_state.n_qubits = 4
    if "ops" not in st.session_state:
        st.session_state.ops = []
    if "gate" not in st.session_state:
        st.session_state.gate = "H"
    if "pending_c" not in st.session_state:
        st.session_state.pending_c = None
    if "theta" not in st.session_state:
        st.session_state.theta = float(np.pi / 2)
    if "init_bits" not in st.session_state:
        st.session_state.init_bits = [0] * st.session_state.n_qubits


def reset_circuit(n: int) -> None:
    # clear gates and pending two-qubit click when n changes or user resets
    st.session_state.n_qubits = n
    st.session_state.ops = []
    st.session_state.pending_c = None
    st.session_state.init_bits = [0] * n
    # checkbox keys keep old |1> values unless dropped
    for k in list(st.session_state.keys()):
        if str(k).startswith("init_"):
            del st.session_state[k]


init_session()

st.title("Quantum Lab")
st.caption("Build a circuit, apply gates on the wires, inspect the statevector.")

# ----- sidebar: register size, init bits, measure -----
with st.sidebar:
    st.header("Register")
    n = st.number_input("Qubits", min_value=1, max_value=8, value=st.session_state.n_qubits, step=1)
    n = int(n)
    if n != st.session_state.n_qubits:
        reset_circuit(n)
        st.rerun()

    st.subheader("Initial bits")
    bits = []
    # stack vertically so ket labels don't wrap in the sidebar
    for i in range(n):
        bits.append(1 if st.checkbox(f"q{i} |1>", value=bool(st.session_state.init_bits[i]), key=f"init_{i}") else 0)
    st.session_state.init_bits = bits

    st.subheader("Measure")
    shots = st.slider("Shots", min_value=1, max_value=2000, value=256, step=1)
    hide_zeros = st.checkbox("Hide ~0 amplitudes", value=True)

    if st.button("Reset circuit", width="stretch"):
        reset_circuit(n)
        st.rerun()

# ----- gate palette -----
st.subheader("Gates")
st.caption("Pick a gate, then click a qubit. Two-qubit gates: click control, then target.")

palette = list(ONE_Q.keys()) + list(TWO_Q.keys())
pcols = st.columns(len(palette))
for i, g in enumerate(palette):
    with pcols[i]:
        kind = "primary" if st.session_state.gate == g else "secondary"
        if st.button(g, key=f"pal_{g}", type=kind, width="stretch"):
            st.session_state.gate = g
            st.session_state.pending_c = None
            st.rerun()

# Ry / CRy need an angle
if st.session_state.gate in ("Ry", "CRy"):
    st.session_state.theta = st.slider("θ (radians)", min_value=0.0, max_value=float(2 * np.pi),
                                       value=float(st.session_state.theta), step=0.01)

sel = st.session_state.gate
if sel in TWO_Q and st.session_state.pending_c is not None:
    st.info(f"{sel}: control = q{st.session_state.pending_c}. Click the target qubit.")
elif sel in TWO_Q:
    st.info(f"{sel}: click the control qubit.")
else:
    st.info(f"{sel}: click a qubit to apply.")

# clickable wires
qcols = st.columns(n)
for i in range(n):
    with qcols[i]:
        if st.button(f"q{i}", key=f"wire_{i}", width="stretch"):
            if sel in ONE_Q:
                op = {"kind": sel, "q": i}
                if sel == "Ry":
                    op["theta"] = float(st.session_state.theta)
                st.session_state.ops.append(op)
            else:
                pending = st.session_state.pending_c
                if pending is None:
                    st.session_state.pending_c = i
                elif pending == i:
                    st.warning("Control and target must differ.")
                else:
                    op = {"kind": sel, "c": pending, "t": i}
                    if sel == "CRy":
                        op["theta"] = float(st.session_state.theta)
                    st.session_state.ops.append(op)
                    st.session_state.pending_c = None
            st.rerun()

# undo last column
uc1, uc2 = st.columns([1, 5])
with uc1:
    if st.button("Undo", disabled=not st.session_state.ops):
        st.session_state.ops.pop()
        st.session_state.pending_c = None
        st.rerun()

# ----- circuit drawing -----
st.subheader("Circuit")
st.markdown(circuit_html(n, st.session_state.ops), unsafe_allow_html=True)

# replay circuit from the initial register
psi = run_circuit(n, st.session_state.init_bits, st.session_state.ops)
labels = hlp.basis_labels(n)
probs = hlp.probs(psi)
probs = probs / probs.sum()  # guard tiny norm drift before sampling

left, right = st.columns(2)

with left:
    st.subheader("State")
    rows = []
    for lab, amp, p in zip(labels, psi, probs):
        if hide_zeros and p < 1e-12:
            continue
        rows.append({"|ψ⟩": f"|{lab}⟩", "amplitude": fmt_amp(amp), "P": float(p)})
    st.dataframe(rows, width="stretch", hide_index=True)

with right:
    st.subheader("Probabilities")
    # ket labels as categories so the bars match the state table
    chart = {f"|{lab}⟩": float(p) for lab, p in zip(labels, probs) if (not hide_zeros) or p >= 1e-12}
    st.bar_chart(chart, y_label="P")

# sampling: freeze counts until the circuit, bits, or shot count changes
st.subheader("Measurement")
meas_sig = (n, tuple(st.session_state.init_bits), tuple(tuple(sorted(op.items())) for op in st.session_state.ops), int(shots))
if st.session_state.get("meas_sig") != meas_sig or "counts" not in st.session_state:
    rng = np.random.default_rng()
    samples = rng.choice(len(labels), size=int(shots), p=probs)
    st.session_state.counts = np.bincount(samples, minlength=len(labels))
    st.session_state.meas_sig = meas_sig
if st.button("Resample"):
    rng = np.random.default_rng()
    samples = rng.choice(len(labels), size=int(shots), p=probs)
    st.session_state.counts = np.bincount(samples, minlength=len(labels))
    st.rerun()
counts = st.session_state.counts
hist = {f"|{lab}⟩": int(c) for lab, c in zip(labels, counts) if c}
st.bar_chart(hist)
st.caption(f"{shots} shots  ·  most frequent: |{labels[int(np.argmax(counts))]}⟩")
