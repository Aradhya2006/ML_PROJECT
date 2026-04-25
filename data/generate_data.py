"""
generate_data.py
Generates synthetic retail dataset for training ML models and Apriori.
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

PRODUCTS = [
    "Milk", "Bread", "Eggs", "Butter", "Cheese",
    "Apple", "Banana", "Orange", "Grapes", "Mango",
    "Chicken", "Fish", "Rice", "Pasta", "Noodles",
    "Shampoo", "Soap", "Toothpaste", "Detergent", "Tissue",
    "Coffee", "Tea", "Sugar", "Salt", "Oil"
]

CATEGORIES = {
    "Milk": "Dairy", "Bread": "Bakery", "Eggs": "Dairy", "Butter": "Dairy", "Cheese": "Dairy",
    "Apple": "Fruits", "Banana": "Fruits", "Orange": "Fruits", "Grapes": "Fruits", "Mango": "Fruits",
    "Chicken": "Meat", "Fish": "Meat", "Rice": "Grains", "Pasta": "Grains", "Noodles": "Grains",
    "Shampoo": "Personal Care", "Soap": "Personal Care", "Toothpaste": "Personal Care",
    "Detergent": "Household", "Tissue": "Household",
    "Coffee": "Beverages", "Tea": "Beverages", "Sugar": "Pantry", "Salt": "Pantry", "Oil": "Pantry"
}

PRICES = {
    "Milk": 45, "Bread": 35, "Eggs": 80, "Butter": 55, "Cheese": 120,
    "Apple": 90, "Banana": 40, "Orange": 60, "Grapes": 100, "Mango": 80,
    "Chicken": 200, "Fish": 180, "Rice": 60, "Pasta": 75, "Noodles": 30,
    "Shampoo": 150, "Soap": 40, "Toothpaste": 80, "Detergent": 200, "Tissue": 90,
    "Coffee": 250, "Tea": 120, "Sugar": 50, "Salt": 20, "Oil": 130
}

# Common item associations (for realistic Apriori patterns)
COMBOS = [
    ["Milk", "Bread", "Eggs"],
    ["Milk", "Butter", "Cheese"],
    ["Apple", "Banana", "Orange"],
    ["Rice", "Oil", "Salt"],
    ["Shampoo", "Soap", "Toothpaste"],
    ["Coffee", "Sugar", "Milk"],
    ["Chicken", "Rice", "Oil"],
    ["Pasta", "Cheese", "Bread"],
    ["Tea", "Sugar", "Milk"],
    ["Fish", "Rice", "Salt"],
]


def generate_transaction_data(n_transactions=1000):
    """Generate transaction-style data (list of items per transaction) for Apriori."""
    transactions = []
    for _ in range(n_transactions):
        # Pick a base combo
        base = random.choice(COMBOS).copy()
        # Add 1-3 random extras
        extras = random.sample([p for p in PRODUCTS if p not in base], k=random.randint(0, 3))
        transaction = list(set(base + extras))
        transactions.append(transaction)
    return transactions


def generate_structured_data(n_customers=2000):
    """Generate tabular data for ML classification/regression/clustering."""
    records = []
    for i in range(n_customers):
        # Customer features
        age = random.randint(18, 70)
        income = random.randint(15000, 120000)
        num_items = random.randint(1, 15)
        
        # Pick random items for the cart
        cart = random.sample(PRODUCTS, k=min(num_items, len(PRODUCTS)))
        cart_value = sum(PRICES[item] for item in cart)
        
        # Category counts
        cat_counts = {}
        for item in cart:
            cat = CATEGORIES[item]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

        # Simulate purchase probability based on features
        buy_prob = (
            0.3
            + 0.2 * (income / 120000)
            + 0.1 * (1 - age / 70)
            - 0.1 * (cart_value / 3000)
            + random.gauss(0, 0.1)
        )
        purchased = int(np.clip(buy_prob, 0, 1) > 0.5)

        records.append({
            "customer_id": i + 1,
            "age": age,
            "income": income,
            "num_items": num_items,
            "cart_value": round(cart_value, 2),
            "has_dairy": int(cat_counts.get("Dairy", 0) > 0),
            "has_fruits": int(cat_counts.get("Fruits", 0) > 0),
            "has_meat": int(cat_counts.get("Meat", 0) > 0),
            "has_grains": int(cat_counts.get("Grains", 0) > 0),
            "has_personal_care": int(cat_counts.get("Personal Care", 0) > 0),
            "has_household": int(cat_counts.get("Household", 0) > 0),
            "has_beverages": int(cat_counts.get("Beverages", 0) > 0),
            "purchased": purchased,
        })

    return pd.DataFrame(records)


def save_transaction_data(transactions, path):
    """Save transactions as CSV with one-hot encoding."""
    # One-hot encode
    rows = []
    for t in transactions:
        row = {p: int(p in t) for p in PRODUCTS}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"Transaction data saved: {path} ({len(df)} rows)")


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Transaction data for Apriori
    transactions = generate_transaction_data(1000)
    save_transaction_data(transactions, os.path.join(out_dir, "transactions.csv"))

    # Structured data for ML
    df = generate_structured_data(2000)
    df.to_csv(os.path.join(out_dir, "customers.csv"), index=False)
    print(f"Customer data saved: {out_dir}/customers.csv ({len(df)} rows)")
