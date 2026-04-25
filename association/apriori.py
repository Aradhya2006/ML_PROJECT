"""
association/apriori.py
Association Rule Mining using mlxtend's Apriori algorithm.
Trains on transaction data and provides product recommendations.
"""

import pandas as pd
import pickle
import os
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "transactions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "ml_models", "apriori_rules.pkl")


def load_transaction_data():
    """Load the one-hot encoded transaction CSV."""
    df = pd.read_csv(DATA_PATH)
    # Ensure boolean dtype (mlxtend requires True/False)
    return df.astype(bool)


def train_apriori(min_support=0.05, min_confidence=0.3, min_lift=1.0):
    """
    Train Apriori and save association rules to disk.
    Returns the rules DataFrame.
    """
    print("Training Apriori...")
    df = load_transaction_data()

    # Mine frequent itemsets
    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)

    if frequent_itemsets.empty:
        print("No frequent itemsets found. Try lowering min_support.")
        return pd.DataFrame()

    # Generate association rules
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence]
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    # Save to disk
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rules, f)

    print(f"Apriori trained: {len(rules)} rules found. Saved to {MODEL_PATH}")
    return rules


def load_rules():
    """Load saved rules from disk. Train if not found."""
    if not os.path.exists(MODEL_PATH):
        return train_apriori()
    with open(MODEL_PATH, "rb") as f:
        rules = pickle.load(f)
    return rules


def get_recommendations(cart_items, top_n=5):
    """
    Given a list of items in the cart, return recommended products.

    Logic:
    - Find rules whose antecedents are a subset of cart_items
    - Collect consequent items not already in cart
    - Rank by lift (descending)

    Returns:
        List of dicts: [{item, confidence, lift, support}]
    """
    rules = load_rules()

    if rules.empty:
        return []

    cart_set = set(cart_items)
    recommendations = {}

    for _, row in rules.iterrows():
        antecedents = set(row["antecedents"])
        consequents = set(row["consequents"])

        # Check if antecedents are fully in cart
        if antecedents.issubset(cart_set):
            for item in consequents:
                if item not in cart_set:
                    # Keep best rule per item
                    if item not in recommendations or row["lift"] > recommendations[item]["lift"]:
                        recommendations[item] = {
                            "item": item,
                            "confidence": round(float(row["confidence"]), 3),
                            "lift": round(float(row["lift"]), 3),
                            "support": round(float(row["support"]), 3),
                        }

    # Sort by lift and return top N
    sorted_recs = sorted(recommendations.values(), key=lambda x: x["lift"], reverse=True)
    return sorted_recs[:top_n]


if __name__ == "__main__":
    # Quick test
    rules = train_apriori()
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))

    cart = ["Milk", "Bread"]
    recs = get_recommendations(cart)
    print(f"\nRecommendations for cart {cart}:")
    for r in recs:
        print(f"  {r['item']} (lift={r['lift']}, conf={r['confidence']})")
