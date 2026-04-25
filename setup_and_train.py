"""
setup_and_train.py
Run this ONCE to:
  1. Generate datasets
  2. Train all ML models
  3. Train Apriori rules
  4. Train Q-Learning agent
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

print("=" * 60)
print("  SmartCart AI — Setup & Training")
print("=" * 60)

# Step 1: Generate data
print("\n[STEP 1/4] Generating datasets...")
import data.generate_data as gd
transactions = gd.generate_transaction_data(1000)
gd.save_transaction_data(transactions, os.path.join(BASE_DIR, "data", "transactions.csv"))
df = gd.generate_structured_data(2000)
df.to_csv(os.path.join(BASE_DIR, "data", "customers.csv"), index=False)
print("  ✓ Datasets generated")

# Step 2: Train ML models
print("\n[STEP 2/4] Training ML models...")
from ml_models.train_models import train_all
results = train_all()
print("  ✓ All ML models trained and saved")

# Step 3: Train Apriori
print("\n[STEP 3/4] Training Apriori association rules...")
from association.apriori import train_apriori
rules = train_apriori(min_support=0.05, min_confidence=0.3)
print(f"  ✓ {len(rules)} association rules mined and saved")

# Step 4: Train Q-Learning
print("\n[STEP 4/4] Training Q-Learning agent...")
from rl.q_learning import train_q_learning
Q = train_q_learning()
print("  ✓ Q-table trained and saved")

print("\n" + "=" * 60)
print("  ✅  SETUP COMPLETE!")
print("  Run:  python app.py")
print("  Open: http://localhost:5000")
print("=" * 60)
