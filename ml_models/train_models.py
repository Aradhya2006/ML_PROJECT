"""
ml_models/train_models.py
Trains ALL ML models: Linear/Multiple Regression, Logistic Regression,
Decision Tree, Random Forest, KNN, SVM, and K-Means clustering.
Saves all models as .pkl files.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, mean_squared_error,
                             r2_score, classification_report)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "customers.csv")
MODEL_DIR = os.path.join(BASE_DIR, "ml_models")

# Feature columns used for classification and regression
FEATURES = [
    "age", "income", "num_items",
    "has_dairy", "has_fruits", "has_meat",
    "has_grains", "has_personal_care", "has_household", "has_beverages"
]
TARGET_CLASS = "purchased"
TARGET_REG = "cart_value"


def load_data():
    """Load and prepare the customer dataset."""
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].values
    y_class = df[TARGET_CLASS].values
    y_reg = df[TARGET_REG].values
    return X, y_class, y_reg, df


def save_model(model, name):
    """Save a model as a .pkl file."""
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved: {path}")


def load_model(name):
    """Load a model from .pkl file."""
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def train_all():
    """Train all models and save them."""
    print("=" * 50)
    print("LOADING DATA...")
    X, y_class, y_reg, df = load_data()

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    save_model(scaler, "scaler")

    # Train/test split
    X_train, X_test, yc_train, yc_test = train_test_split(
        X_scaled, y_class, test_size=0.2, random_state=42)
    _, _, yr_train, yr_test = train_test_split(
        X_scaled, y_reg, test_size=0.2, random_state=42)

    results = {}

    # -------------------------------------------------------
    # 1. LINEAR REGRESSION (predict cart value)
    # -------------------------------------------------------
    print("\n[1] Linear Regression (cart value prediction)...")
    lr = LinearRegression()
    lr.fit(X_train, yr_train)
    yr_pred = lr.predict(X_test)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2 = r2_score(yr_test, yr_pred)
    save_model(lr, "linear_regression")
    results["Linear Regression"] = {"RMSE": round(rmse, 2), "R2": round(r2, 4)}
    print(f"  RMSE={rmse:.2f}, R²={r2:.4f}")

    # -------------------------------------------------------
    # 2. MULTIPLE LINEAR REGRESSION (same model, all features = multiple)
    # -------------------------------------------------------
    print("\n[2] Multiple Linear Regression (all features)...")
    mlr = LinearRegression()
    mlr.fit(X_train, yr_train)  # already uses all features
    yr_pred2 = mlr.predict(X_test)
    rmse2 = np.sqrt(mean_squared_error(yr_test, yr_pred2))
    r2_2 = r2_score(yr_test, yr_pred2)
    save_model(mlr, "multiple_linear_regression")
    results["Multiple Linear Regression"] = {"RMSE": round(rmse2, 2), "R2": round(r2_2, 4)}
    print(f"  RMSE={rmse2:.2f}, R²={r2_2:.4f}")

    # -------------------------------------------------------
    # 3. LOGISTIC REGRESSION (buy/not buy)
    # -------------------------------------------------------
    print("\n[3] Logistic Regression (purchase classification)...")
    log_reg = LogisticRegression(max_iter=500, random_state=42)
    log_reg.fit(X_train, yc_train)
    yc_pred = log_reg.predict(X_test)
    acc = accuracy_score(yc_test, yc_pred)
    save_model(log_reg, "logistic_regression")
    results["Logistic Regression"] = {"Accuracy": round(acc, 4)}
    print(f"  Accuracy={acc:.4f}")

    # -------------------------------------------------------
    # 4. DECISION TREE
    # -------------------------------------------------------
    print("\n[4] Decision Tree Classifier...")
    dt = DecisionTreeClassifier(max_depth=6, random_state=42)
    dt.fit(X_train, yc_train)
    dt_pred = dt.predict(X_test)
    dt_acc = accuracy_score(yc_test, dt_pred)
    save_model(dt, "decision_tree")
    results["Decision Tree"] = {"Accuracy": round(dt_acc, 4)}
    print(f"  Accuracy={dt_acc:.4f}")

    # -------------------------------------------------------
    # 5. RANDOM FOREST
    # -------------------------------------------------------
    print("\n[5] Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, yc_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(yc_test, rf_pred)
    save_model(rf, "random_forest")
    results["Random Forest"] = {"Accuracy": round(rf_acc, 4)}
    print(f"  Accuracy={rf_acc:.4f}")

    # -------------------------------------------------------
    # 6. KNN
    # -------------------------------------------------------
    print("\n[6] K-Nearest Neighbors...")
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train, yc_train)
    knn_pred = knn.predict(X_test)
    knn_acc = accuracy_score(yc_test, knn_pred)
    save_model(knn, "knn")
    results["KNN"] = {"Accuracy": round(knn_acc, 4)}
    print(f"  Accuracy={knn_acc:.4f}")

    # -------------------------------------------------------
    # 7. SVM
    # -------------------------------------------------------
    print("\n[7] Support Vector Machine...")
    svm = SVC(kernel="rbf", probability=True, random_state=42)
    svm.fit(X_train, yc_train)
    svm_pred = svm.predict(X_test)
    svm_acc = accuracy_score(yc_test, svm_pred)
    save_model(svm, "svm")
    results["SVM"] = {"Accuracy": round(svm_acc, 4)}
    print(f"  Accuracy={svm_acc:.4f}")

    # -------------------------------------------------------
    # 8. K-MEANS CLUSTERING (customer segmentation)
    # -------------------------------------------------------
    print("\n[8] K-Means Clustering (customer segmentation)...")
    # Use only age, income, cart_value for clustering (interpretable)
    cluster_features = df[["age", "income", "cart_value"]].values
    cluster_scaler = StandardScaler()
    X_cluster = cluster_scaler.fit_transform(cluster_features)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(X_cluster)
    save_model(kmeans, "kmeans")
    save_model(cluster_scaler, "cluster_scaler")

    # Segment labels based on cluster centers (income + cart_value order)
    centers = kmeans.cluster_centers_
    # Sort clusters by income (index 1 in scaled space)
    order = np.argsort(centers[:, 1])
    SEGMENT_NAMES = ["Budget Shopper", "Occasional Buyer", "Regular Customer", "Premium Shopper"]
    segment_map = {cluster_id: SEGMENT_NAMES[rank] for rank, cluster_id in enumerate(order)}
    save_model(segment_map, "segment_map")

    print(f"  Cluster centers (scaled):\n{np.round(centers, 2)}")
    print(f"  Segment map: {segment_map}")

    # Save results summary
    save_model(results, "model_results")

    print("\n" + "=" * 50)
    print("ALL MODELS TRAINED SUCCESSFULLY!")
    print("=" * 50)
    for model_name, metrics in results.items():
        print(f"  {model_name}: {metrics}")

    return results


# -------------------------------------------------------
# PREDICTION FUNCTIONS (used by Flask backend)
# -------------------------------------------------------

def predict_purchase_probability(features_dict):
    """
    Predict purchase probability using the best classifier (Random Forest).
    features_dict: {"age": 30, "income": 50000, "num_items": 5, ...}
    Returns: float (0-1)
    """
    scaler = load_model("scaler")
    rf = load_model("random_forest")

    X = np.array([[
        features_dict.get("age", 30),
        features_dict.get("income", 50000),
        features_dict.get("num_items", 5),
        features_dict.get("has_dairy", 0),
        features_dict.get("has_fruits", 0),
        features_dict.get("has_meat", 0),
        features_dict.get("has_grains", 0),
        features_dict.get("has_personal_care", 0),
        features_dict.get("has_household", 0),
        features_dict.get("has_beverages", 0),
    ]])

    X_scaled = scaler.transform(X)
    prob = rf.predict_proba(X_scaled)[0][1]
    return round(float(prob), 4)


def predict_cart_value(features_dict):
    """
    Predict cart value using Multiple Linear Regression.
    Returns: float (predicted cart value in INR)
    """
    scaler = load_model("scaler")
    mlr = load_model("multiple_linear_regression")

    X = np.array([[
        features_dict.get("age", 30),
        features_dict.get("income", 50000),
        features_dict.get("num_items", 5),
        features_dict.get("has_dairy", 0),
        features_dict.get("has_fruits", 0),
        features_dict.get("has_meat", 0),
        features_dict.get("has_grains", 0),
        features_dict.get("has_personal_care", 0),
        features_dict.get("has_household", 0),
        features_dict.get("has_beverages", 0),
    ]])

    X_scaled = scaler.transform(X)
    value = mlr.predict(X_scaled)[0]
    return round(float(value), 2)


def predict_segment(age, income, cart_value):
    """
    Predict customer segment using K-Means.
    Returns: str (segment name)
    """
    kmeans = load_model("kmeans")
    cluster_scaler = load_model("cluster_scaler")
    segment_map = load_model("segment_map")

    X = np.array([[age, income, cart_value]])
    X_scaled = cluster_scaler.transform(X)
    cluster = int(kmeans.predict(X_scaled)[0])
    segment = segment_map.get(cluster, "Regular Customer")
    return segment


def get_model_accuracies():
    """Return saved model accuracy results."""
    try:
        return load_model("model_results")
    except Exception:
        return {}


if __name__ == "__main__":
    train_all()

    # Quick prediction test
    test_features = {
        "age": 35, "income": 60000, "num_items": 7,
        "has_dairy": 1, "has_fruits": 1, "has_meat": 0,
        "has_grains": 1, "has_personal_care": 0, "has_household": 0, "has_beverages": 1
    }
    prob = predict_purchase_probability(test_features)
    val = predict_cart_value(test_features)
    seg = predict_segment(35, 60000, val)
    print(f"\nTest Predictions:")
    print(f"  Purchase Probability: {prob}")
    print(f"  Predicted Cart Value: ₹{val}")
    print(f"  Customer Segment:     {seg}")
