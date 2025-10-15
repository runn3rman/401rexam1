# Find the long-term distribution of a Markov chain
import numpy as np

# How likely we are to move from one state to another
P = np.array([
    [0.0, 0.7, 0.3, 0.0],  # From A: 70% to B, 30% to C
    [0.0, 0.2, 0.0, 0.8],  # From B: 20% stay, 80% to D
    [0.0, 0.9, 0.0, 0.1],  # From C: 90% to B, 10% to D
    [0.5, 0.0, 0.0, 0.5],  # From D: 50% to A, 50% stay
])

states = ["A", "B", "C", "D"]

def solve_linear_system(P):
    """Method 1: Solve equations directly"""
    n = P.shape[0]
    A = (np.eye(n) - P.T)
    A[-1, :] = 1.0  # Make sure probabilities sum to 1
    b = np.zeros(n)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    pi = np.maximum(pi, 0.0)  # No negative probabilities
    return pi / pi.sum()

def power_iteration(P, start=None):
    """Method 2: Keep multiplying until it stops changing"""
    n = P.shape[0]
    if start is None:
        v = np.full(n, 1.0 / n)  # Start with equal probabilities
    else:
        v = start.astype(float)
        v /= v.sum()
    
    for _ in range(10000):
        v_next = v @ P
        if np.linalg.norm(v_next - v, ord=1) < 1e-12:
            v = v_next
            break
        v = v_next
    return v / v.sum()

# Try both methods
pi1 = solve_linear_system(P)
pi2 = power_iteration(P)

def print_distribution(pi):
    for s, p in zip(states, pi):
        print(f"{s}: {p:.6f}")

print("Long-term distribution (method 1):")
print_distribution(pi1)

print("\nLong-term distribution (method 2):")
print_distribution(pi2)

# Test starting from different places
print("\nStarting from equal probabilities:")
start_equal = np.array([0.25, 0.25, 0.25, 0.25])
result = power_iteration(P, start_equal)
print_distribution(result)

print("\nStarting from state A only:")
start_A = np.array([1.0, 0.0, 0.0, 0.0])
result = power_iteration(P, start_A)
print_distribution(result)
