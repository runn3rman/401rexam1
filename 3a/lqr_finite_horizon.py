# Find best control inputs for a linear system
import numpy as np

# How the system changes over time: x_next = A*x + B*u
A = np.array([[1, 2, -1],
              [-4, 1,  2],
              [-1, -1, 3]], dtype=float)

# How control inputs affect the system
B = np.array([[ 1,  2],
              [ 5, -1],
              [-1,  3]], dtype=float)

# Cost of being away from zero
Q = np.array([[ 5, -4, 0],
              [-4, 16, 8],
              [ 0,  8, 5]], dtype=float)

# Cost of using control inputs
R = np.array([[5, 0],
              [0, 2]], dtype=float)

# Starting position
x0 = np.array([[20.0],
               [20.0],
               [20.0]])

N = 7  # Number of time steps
Qf = Q.copy()  # Final cost

# Work backwards to find optimal control gains
n, m = A.shape[0], B.shape[1]
P = [None] * (N + 1)  # Cost matrices
K = [None] * N        # Control gains

P[N] = Qf  # Start with final cost
for k in reversed(range(N)):
    S = R + B.T @ P[k+1] @ B
    K[k] = np.linalg.solve(S, B.T @ P[k+1] @ A)
    P[k] = Q + A.T @ P[k+1] @ (A - B @ K[k])

# Simulate forward with optimal control
states = [x0]
controls = []
for k in range(N):
    u = -K[k] @ states[-1]  # Optimal control
    controls.append(u)
    states.append(A @ states[-1] + B @ u)

# Check that our cost calculation is correct
cost_from_matrix = float(x0.T @ P[0] @ x0)
cost_from_simulation = 0.0
for k in range(N):
    cost_from_simulation += float(states[k].T @ Q @ states[k] + controls[k].T @ R @ controls[k])
cost_from_simulation += float(states[N].T @ Q @ states[N])

np.set_printoptions(precision=6, suppress=True)

print("Total cost (from matrix):", cost_from_matrix)
print("Total cost (from simulation):", cost_from_simulation)
print()

print("Optimal control inputs:")
for k in range(N):
    print(f"u_{k} =\n{controls[k]}")

print("\nFinal state:")
print(states[N])
