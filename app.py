"""
app.py
Flask backend for Smart Shopping Recommendation System.
APIs:
  POST /recommend  - Apriori recommendations
  POST /predict    - ML predictions (buy prob, cart value, segment)
  POST /action     - Q-Learning best action
  GET  /products   - List of available products
  GET  /models     - Model accuracy summary
"""

import os
import sys
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Add project root to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from association.apriori import get_recommendations
from rl.q_learning import get_best_action
from ml_models.train_models import (
    predict_purchase_probability,
    predict_cart_value,
    predict_segment,
    get_model_accuracies
)

app = Flask(__name__)
CORS(app)

# Product catalog
PRODUCTS = [
    {"name": "Milk",       "category": "Dairy",         "price": 45,  "icon": "🥛"},
    {"name": "Bread",      "category": "Bakery",        "price": 35,  "icon": "🍞"},
    {"name": "Eggs",       "category": "Dairy",         "price": 80,  "icon": "🥚"},
    {"name": "Butter",     "category": "Dairy",         "price": 55,  "icon": "🧈"},
    {"name": "Cheese",     "category": "Dairy",         "price": 120, "icon": "🧀"},
    {"name": "Apple",      "category": "Fruits",        "price": 90,  "icon": "🍎"},
    {"name": "Banana",     "category": "Fruits",        "price": 40,  "icon": "🍌"},
    {"name": "Orange",     "category": "Fruits",        "price": 60,  "icon": "🍊"},
    {"name": "Grapes",     "category": "Fruits",        "price": 100, "icon": "🍇"},
    {"name": "Mango",      "category": "Fruits",        "price": 80,  "icon": "🥭"},
    {"name": "Chicken",    "category": "Meat",          "price": 200, "icon": "🍗"},
    {"name": "Fish",       "category": "Meat",          "price": 180, "icon": "🐟"},
    {"name": "Rice",       "category": "Grains",        "price": 60,  "icon": "🍚"},
    {"name": "Pasta",      "category": "Grains",        "price": 75,  "icon": "🍝"},
    {"name": "Noodles",    "category": "Grains",        "price": 30,  "icon": "🍜"},
    {"name": "Shampoo",    "category": "Personal Care", "price": 150, "icon": "🧴"},
    {"name": "Soap",       "category": "Personal Care", "price": 40,  "icon": "🧼"},
    {"name": "Toothpaste", "category": "Personal Care", "price": 80,  "icon": "🦷"},
    {"name": "Detergent",  "category": "Household",     "price": 200, "icon": "🧹"},
    {"name": "Tissue",     "category": "Household",     "price": 90,  "icon": "🧻"},
    {"name": "Coffee",     "category": "Beverages",     "price": 250, "icon": "☕"},
    {"name": "Tea",        "category": "Beverages",     "price": 120, "icon": "🍵"},
    {"name": "Sugar",      "category": "Pantry",        "price": 50,  "icon": "🍬"},
    {"name": "Salt",       "category": "Pantry",        "price": 20,  "icon": "🧂"},
    {"name": "Oil",        "category": "Pantry",        "price": 130, "icon": "🫙"},
]

PRODUCT_PRICES = {p["name"]: p["price"] for p in PRODUCTS}
PRODUCT_CATEGORIES = {p["name"]: p["category"] for p in PRODUCTS}

CATEGORY_FEATURES = {
    "Dairy":         "has_dairy",
    "Bakery":        "has_dairy",   # treat Bakery as Dairy for simplicity
    "Fruits":        "has_fruits",
    "Meat":          "has_meat",
    "Grains":        "has_grains",
    "Personal Care": "has_personal_care",
    "Household":     "has_household",
    "Beverages":     "has_beverages",
    "Pantry":        "has_grains",  # treat Pantry as Grains
}


def build_feature_dict(cart_items, age=30, income=50000):
    """Build feature dict from cart items for ML predictions."""
    categories = set(PRODUCT_CATEGORIES.get(item, "") for item in cart_items)
    cart_value = sum(PRODUCT_PRICES.get(item, 50) for item in cart_items)

    features = {
        "age": age,
        "income": income,
        "num_items": len(cart_items),
        "cart_value": cart_value,
        "has_dairy": int(any(c in categories for c in ["Dairy", "Bakery"])),
        "has_fruits": int("Fruits" in categories),
        "has_meat": int("Meat" in categories),
        "has_grains": int(any(c in categories for c in ["Grains", "Pantry"])),
        "has_personal_care": int("Personal Care" in categories),
        "has_household": int("Household" in categories),
        "has_beverages": int("Beverages" in categories),
    }
    return features


# -------------------------------------------------------
# ROUTES
# -------------------------------------------------------

@app.route("/")
def index():
    """Serve the main HTML page."""
    return render_template("index.html")


@app.route("/products", methods=["GET"])
def get_products():
    """Return full product catalog."""
    return jsonify({"products": PRODUCTS})


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    POST /recommend
    Body: {"cart": ["Milk", "Bread"]}
    Returns: {"recommendations": [...]}
    """
    try:
        data = request.get_json()
        cart = data.get("cart", [])

        if not cart:
            return jsonify({"error": "Cart is empty"}), 400

        recs = get_recommendations(cart, top_n=5)
        return jsonify({
            "recommendations": recs,
            "cart": cart,
            "count": len(recs)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: {"cart": ["Milk", "Eggs"], "age": 30, "income": 50000}
    Returns: purchase_probability, predicted_cart_value, segment, model_accuracies
    """
    try:
        data = request.get_json()
        cart = data.get("cart", [])
        age = int(data.get("age", 30))
        income = int(data.get("income", 50000))

        if not cart:
            return jsonify({"error": "Cart is empty"}), 400

        features = build_feature_dict(cart, age, income)

        purchase_prob = predict_purchase_probability(features)
        predicted_value = predict_cart_value(features)
        actual_value = features["cart_value"]
        segment = predict_segment(age, income, actual_value)
        accuracies = get_model_accuracies()

        return jsonify({
            "purchase_probability": purchase_prob,
            "purchase_probability_pct": round(purchase_prob * 100, 1),
            "predicted_cart_value": predicted_value,
            "actual_cart_value": actual_value,
            "customer_segment": segment,
            "model_accuracies": accuracies,
            "features_used": features
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/action", methods=["POST"])
def action():
    """
    POST /action
    Body: {"cart": ["Milk", "Eggs", "Chicken"]}
    Returns: best RL action + Q-values
    """
    try:
        data = request.get_json()
        cart = data.get("cart", [])

        if not cart:
            return jsonify({"error": "Cart is empty"}), 400

        cart_value = sum(PRODUCT_PRICES.get(item, 50) for item in cart)
        result = get_best_action(cart, cart_value=cart_value)

        # Add a human-friendly message
        action_messages = {
            "No Action": "The customer is likely to purchase. No intervention needed.",
            "Recommend Item": "Suggest complementary products to increase cart value.",
            "Give Discount": "Offer a discount coupon to encourage purchase completion.",
        }
        result["message"] = action_messages.get(result["action"], "")
        result["cart"] = cart

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/models", methods=["GET"])
def model_info():
    """Return model performance metrics."""
    try:
        accuracies = get_model_accuracies()
        return jsonify({"model_accuracies": accuracies})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Smart Shopping Recommendation System...")
    print("Visit: http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
