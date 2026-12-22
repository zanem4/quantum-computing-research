import numpy as np

H = np.array([
    [1, 1],
    [1, -1]
]) / np.sqrt(2)

Z = np.array([
    [1,  0],
    [0, -1]
])

X = np.array([
    [0, 1],
    [1, 0]
])

state = np.array([np.sqrt(0.8), np.sqrt(0.2)])

def probs(state):
    return np.abs(state)**2

print("Before amplitudes:", state, ", Probabilities:", probs(state))

state = X @ state

print("After X:", state, ", Probabilities:", probs(state))

state = X @ state
print("After XX:", state, ", Probabilities:", probs(state))