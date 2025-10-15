# Update beliefs when you see noisy observations
import numpy as np

states = ["A", "B", "C", "D"]
state_to_index = {s: i for i, s in enumerate(states)}

# Where you can go from each state
neighbors = {
    "A": ["B", "C"],
    "B": ["B", "D"],
    "C": ["B", "D"],
    "D": ["A", "D"],
}

# Simple policy: go to first neighbor alphabetically
policy = {"A": "B", "B": "B", "C": "B", "D": "A"}

def get_transition_matrix():
    """Build matrix showing where we're likely to go next"""
    P = np.zeros((4, 4))
    for state in states:
        chosen_action = policy[state]
        options = neighbors[state]
        other_action = options[0] if options[1] == chosen_action else options[1]
        
        # 75% chance to go where we want, 25% chance to go somewhere else
        P[state_to_index[state], state_to_index[chosen_action]] = 0.75
        P[state_to_index[state], state_to_index[other_action]] = 0.25
    return P

def get_observation_likelihood(observation):
    """How likely is this observation from each state?"""
    L = np.zeros(4)
    for state in states:
        prob = 0.5 if observation == state else 0.0
        # Also get some probability from neighboring states
        for neighbor in neighbors[state]:
            if observation == neighbor:
                prob += 0.25
        L[state_to_index[state]] = prob
    return L

def update_belief(current_belief, observation):
    """Update our belief about where we are after seeing an observation"""
    P = get_transition_matrix()
    predicted_belief = current_belief @ P  # Where we think we'll be
    
    L = get_observation_likelihood(observation)  # How likely is this observation?
    unnormalized = predicted_belief * L
    
    total = unnormalized.sum()
    if total == 0:
        raise ValueError("This observation is impossible!")
    
    return unnormalized / total  # Normalize to get probabilities

if __name__ == "__main__":
    # Example: start with some belief about where we are
    current_belief = np.array([0.4, 0.1, 0.5, 0.0])  # 40% A, 10% B, 50% C, 0% D
    observation = "C"  # We observe being in state C
    
    new_belief = update_belief(current_belief, observation)
    
    print("Updated belief after seeing observation 'C':")
    for state, prob in zip(states, new_belief):
        print(f"{state}: {prob:.6f}")
