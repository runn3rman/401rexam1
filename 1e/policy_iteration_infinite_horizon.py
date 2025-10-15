# Find best strategy by improving policies
import numpy as np

states = ["A", "B", "C", "D"]
state_to_index = {s: i for i, s in enumerate(states)}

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

def evaluate_policy(policy):
    """Figure out how good a policy is by solving equations"""
    n = len(states)
    A = np.eye(n)
    b = np.zeros(n)
    
    for state in states:
        i = state_to_index[state]
        action = policy[state]
        j = state_to_index[action]
        A[i, j] -= gamma
        b[i] = get_cost(state, action)
    
    V = np.linalg.solve(A, b)
    return {s: float(V[state_to_index[s]]) for s in states}

def improve_policy(V):
    """Find a better policy given current values"""
    new_policy = {}
    for state in states:
        best_action = None
        best_cost = float("inf")
        for action in sorted(actions[state]):  # Sort for consistency
            total_cost = get_cost(state, action) + gamma * V[action]
            if total_cost < best_cost:
                best_cost = total_cost
                best_action = action
        new_policy[state] = best_action
    return new_policy

def find_best_strategy():
    """Start with a simple policy and keep improving it"""
    # Start with first available action from each state
    policy = {state: actions[state][0] for state in states}
    iterations = 0
    
    while True:
        V = evaluate_policy(policy)
        new_policy = improve_policy(V)
        iterations += 1
        
        # Stop if policy doesn't change
        if all(new_policy[s] == policy[s] for s in states):
            return V, new_policy, iterations
        policy = new_policy

if __name__ == "__main__":
    V, policy, iters = find_best_strategy()
    
    print("Best long-term costs:")
    for s in states:
        print(f"  {s}: {V[s]:.6f}")
    
    print("\nBest actions:")
    for s in states:
        print(f"  {s}: {policy[s]}")
    
    print(f"\nFound solution in {iters} steps")
