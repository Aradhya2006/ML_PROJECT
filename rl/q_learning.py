"""
rl/q_learning.py
Q-Learning from scratch (no RL library).

State  : discretized cart value bucket (0-4)
Actions: 0=No Action, 1=Recommend Item, 2=Give Discount
Reward : +10 if purchase, -1 if no purchase, +5 if discount leads to purchase
"""

import numpy as np
import pickle
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "ml_models", "q_table.pkl")

# RL Hyperparameters
ACTIONS = ["No Action", "Recommend Item", "Give Discount"]
N_STATES = 5          # Cart value buckets: 0-499, 500-999, 1000-1499, 1500-1999, 2000+
N_ACTIONS = len(ACTIONS)
ALPHA = 0.1           # Learning rate
GAMMA = 0.9           # Discount factor
EPSILON = 0.2         # Exploration rate
N_EPISODES = 5000     # Training episodes

ACTION_REWARDS = {
    # (action_idx, purchased) -> reward
    (0, 1): 5,    # No action, bought anyway
    (0, 0): -2,   # No action, didn't buy
    (1, 1): 10,   # Recommended, bought
    (1, 0): 0,    # Recommended, didn't buy
    (2, 1): 15,   # Discounted, bought (best outcome)
    (2, 0): -5,   # Discounted, didn't buy (wasted discount)
}


def cart_value_to_state(cart_value):
    """Convert numeric cart value into a discrete state index."""
    if cart_value < 200:
        return 0
    elif cart_value < 500:
        return 1
    elif cart_value < 1000:
        return 2
    elif cart_value < 1500:
        return 3
    else:
        return 4


def simulate_purchase(state, action):
    """
    Simulate whether a customer purchases given state and action.
    Higher state (more expensive cart) + discount => higher purchase chance.
    """
    base_probs = [0.3, 0.4, 0.5, 0.55, 0.6]  # by state
    prob = base_probs[state]
    if action == 1:  # recommend
        prob += 0.1
    elif action == 2:  # discount
        prob += 0.2
    prob = min(prob, 0.95)
    return int(np.random.random() < prob)


def train_q_learning():
    """
    Train Q-table via Q-Learning.
    Uses epsilon-greedy exploration.
    """
    print("Training Q-Learning agent...")
    Q = np.zeros((N_STATES, N_ACTIONS))

    for episode in range(N_EPISODES):
        # Random initial state
        state = np.random.randint(0, N_STATES)

        # Epsilon-greedy action selection
        if np.random.random() < EPSILON:
            action = np.random.randint(0, N_ACTIONS)
        else:
            action = np.argmax(Q[state])

        # Simulate outcome
        purchased = simulate_purchase(state, action)
        reward = ACTION_REWARDS[(action, purchased)]

        # Q-value update (one-step, terminal episode)
        Q[state, action] += ALPHA * (reward - Q[state, action])

        # Decay epsilon slightly
        if episode % 500 == 0 and EPSILON > 0.05:
            pass  # Keep fixed epsilon for simplicity

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(Q, f)

    print(f"Q-table trained and saved to {MODEL_PATH}")
    print("Q-Table:\n", np.round(Q, 2))
    return Q


def load_q_table():
    """Load saved Q-table or train a new one."""
    if not os.path.exists(MODEL_PATH):
        return train_q_learning()
    with open(MODEL_PATH, "rb") as f:
        Q = pickle.load(f)
    return Q


def get_best_action(cart_items, cart_value=None):
    """
    Given a cart (list of item names) and optional cart value,
    return the best action the system should take.

    Returns:
        dict: {action, action_index, q_values, state}
    """
    # Estimate cart value if not provided
    PRICES = {
        "Milk": 45, "Bread": 35, "Eggs": 80, "Butter": 55, "Cheese": 120,
        "Apple": 90, "Banana": 40, "Orange": 60, "Grapes": 100, "Mango": 80,
        "Chicken": 200, "Fish": 180, "Rice": 60, "Pasta": 75, "Noodles": 30,
        "Shampoo": 150, "Soap": 40, "Toothpaste": 80, "Detergent": 200, "Tissue": 90,
        "Coffee": 250, "Tea": 120, "Sugar": 50, "Salt": 20, "Oil": 130
    }

    if cart_value is None:
        cart_value = sum(PRICES.get(item, 50) for item in cart_items)

    state = cart_value_to_state(cart_value)
    Q = load_q_table()

    action_idx = int(np.argmax(Q[state]))
    q_vals = Q[state].tolist()

    return {
        "action": ACTIONS[action_idx],
        "action_index": action_idx,
        "state": state,
        "cart_value": round(cart_value, 2),
        "q_values": {
            ACTIONS[i]: round(q_vals[i], 3) for i in range(N_ACTIONS)
        }
    }


if __name__ == "__main__":
    train_q_learning()
    result = get_best_action(["Milk", "Eggs", "Chicken", "Rice"], cart_value=385)
    print("\nBest Action Result:", result)
