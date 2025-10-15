# Find the best long-term strategy
import numpy as np

states = ["A", "B", "C", "D"]

# Where you can go from each state
actions = {
    "A": ["B", "C"],
    "B": ["B", "D"],
    "C": ["B", "D"],
    "D": ["A", "D"],
}

# Cost of being in each state
base_cost = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 0.0}

gamma = 0.6  # How much we care about future vs present

def get_cost(state, action):
    """Total cost of taking this action from this state"""
    cost = base_cost[state]
    if action == state:  # Staying costs extra
        cost += 1.0
    return cost

def find_best_strategy():
    """Keep improving until we can't do better"""
    V = {s: 0.0 for s in states}  # Start with no value
    iterations = 0

    while True:
        V_new = {}
        max_change = 0.0

        for state in states:
            best_cost = float("inf")
            for action in actions[state]:
                # Cost now + discounted future cost
                total_cost = get_cost(state, action) + gamma * V[action]
                if total_cost < best_cost:
                    best_cost = total_cost
            V_new[state] = best_cost
            max_change = max(max_change, abs(V_new[state] - V[state]))

        V = V_new
        iterations += 1
        if max_change < 1e-6:  # Stop when changes are tiny
            break

    # Find best action for each state
    policy = {}
    for state in states:
        best_action = None
        best_cost = float("inf")
        for action in actions[state]:
            total_cost = get_cost(state, action) + gamma * V[action]
            if total_cost < best_cost:
                best_cost = total_cost
                best_action = action
        policy[state] = best_action

    return V, policy, iterations

if __name__ == "__main__":
    V, policy, iters = find_best_strategy()

    print("Best long-term costs:")
    for s in states:
        print(f"  {s}: {V[s]:.6f}")
    
    print("\nBest actions:")
    for s in states:
        print(f"  {s}: {policy[s]}")
    
    print(f"\nFound solution in {iters} steps")
