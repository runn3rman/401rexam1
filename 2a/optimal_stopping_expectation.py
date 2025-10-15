# When to stop and take an offer
import math

N = 10  # Number of chances
r = 0.1  # Interest rate
beta = 1.0 / (1.0 + r)  # Discount factor

# Average value of a random offer (between 0 and 50)
avg_offer = (50.0**3) / (3.0 * 1250.0)

def expected_max(threshold):
    """Expected value of max(offer, threshold)"""
    if threshold <= 0.0:
        return avg_offer
    if threshold >= 50.0:
        return threshold
    return (threshold**3) / 2500.0 + (125000.0 - threshold**3) / 3750.0

def find_optimal_values():
    """Work backwards to find when to stop"""
    V = [0.0] * (N + 1)
    V[N] = avg_offer  # At the end, take whatever you get
    
    for k in range(N - 1, -1, -1):
        # Threshold is discounted future value
        threshold = beta * V[k + 1]
        V[k] = expected_max(threshold)
    
    return V

if __name__ == "__main__":
    values = find_optimal_values()
    print("Expected values at each step:")
    for k, val in enumerate(values):
        print(f"Step {k:2d}: {val:.12f}")
