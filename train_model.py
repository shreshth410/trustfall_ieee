import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load data
df = pd.read_csv("training_data.csv")

# Features and target
feature_cols = [
    "aggression_score",
    "cooperation_trend",
    "volatility",
    "noisy_reputation",
    "opponent_energy",
    "round",
    "rounds_remaining",
    "resource_percentile",
]
X = df[feature_cols]
y = (df["optimal_response"] == "COOPERATE").astype(int)  # 1 = COOPERATE, 0 = DEFECT

# Class imbalance handling
n_defect = (y == 0).sum()
n_cooperate = (y == 1).sum()
spw = n_cooperate / n_defect  # scale_pos_weight counteracts COOPERATE bias
print(f"Class distribution — COOPERATE: {n_cooperate}, DEFECT: {n_defect}")
print(f"scale_pos_weight: {spw:.3f}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

# Train XGBoost
model = XGBClassifier(
    n_estimators=250,
    max_depth=24,
    learning_rate=0.1,
    scale_pos_weight=spw,
    eval_metric="logloss",
    random_state=42,
    use_label_encoder=False,
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\n— Classification Report —")
print(classification_report(y_test, y_pred, target_names=["DEFECT", "COOPERATE"]))

# Feature importance
print("— Feature Importance —")
for name, score in sorted(
    zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
):
    print(f"  {name:25s} {score:.4f}")

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
import os
size_bytes = os.path.getsize("model.pkl")
if size_bytes < 1024 * 1024:
    print(f"\nModel saved to model.pkl ({size_bytes / 1024:.1f} KB)")
else:
    print(f"\nModel saved to model.pkl ({size_bytes / (1024 * 1024):.2f} MB)")
