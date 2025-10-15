# Find best actions when movement is noisy
import numpy as np

states = ["A", "B", "C", "D"]

# Where you can go from each state
actions = {
    "A": ["B", "C"],
    "B": ["B", "D"], 
    "C": ["B", "D"],
    "D": ["A", "D"],
}

# Cost of being in each state at each time
costs = {
    0: {"A": 1, "B": 4, "C": 2, "D": 0},
    1: {"A": 2, "B": 3, "C": 1, "D": 5},
    2: {"A": 3, "B": 2, "C": 2, "D": 0},
    3: {"A": 4, "B": 1, "C": 1, "D": 5},
    4: {"A": 0, "B": 5, "C": 5, "D": 0},
}

N = 4  # Number of steps

def get_other_action(state, action):
    """Get the other possible action from this state"""
    options = actions[state]
    return options[0] if options[1] == action else options[1]

def solve_with_noise(noise_prob=0.75):
    """Find best actions when movement is 75% reliable"""
    # V[k][s] = best total cost from state s at time k
    # U[k][s] = best action to take from state s at time k
    V = {k: {s: 0.0 for s in states} for k in range(N + 1)}
    U = {k: {s: None for s in states} for k in range(N + 1)}

    # At the end, just pay the final cost
    for s in states:
        V[N][s] = float(costs[N][s])
        U[N][s] = None

    # Work backwards from the end
    for k in range(N - 1, -1, -1):
        for s in states:
            current_cost = float(costs[k][s])
            best_total = float("inf")
            best_action = None
            
            for action in actions[s]:
                # Expected future cost
                good_outcome = V[k + 1][action]
                bad_outcome = V[k + 1][get_other_action(s, action)]
                expected_future = noise_prob * good_outcome + (1 - noise_prob) * bad_outcome
                total_cost = current_cost + expected_future
                
                if total_cost < best_total:
                    best_total = total_cost
                    best_action = action
                    
            V[k][s] = best_total
            U[k][s] = best_action
    return V, U

def print_results(V, U):
    """Show the best costs and actions"""
    print("Best total costs:")
    print("     ", end="")
    for k in range(N + 1):
        print(f"k={k:2d}  ", end="")
    print()
    
    for s in states:
        print(f"{s}:   ", end="")
        for k in range(N + 1):
            print(f"{V[k][s]:7.3f} ", end="")
        print()
    
    print("\nBest actions:")
    print("     ", end="")
    for k in range(N + 1):
        print(f"k={k:2d}  ", end="")
    print()
    
    for s in states:
        print(f"{s}:   ", end="")
        for k in range(N + 1):
            action = U[k][s] if U[k][s] is not None else "—"
            print(f"{action:>7} ", end="")
        print()

if __name__ == "__main__":
    V, U = solve_with_noise(noise_prob=0.75)
    print_results(V, U)
