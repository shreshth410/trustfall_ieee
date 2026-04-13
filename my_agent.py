import os
import pickle
import numpy as np

model = None


def initialize():
    global model
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)


def decide(state: dict) -> str:
    rounds_left = state.get("rounds_remaining", 500)

    if rounds_left <= 5:
        return "DEFECT"

    features = np.array([[
        state.get("aggression_score",    0.5),
        state.get("cooperation_trend",   0.5),
        state.get("volatility",          0.5),
        state.get("noisy_reputation",    0.5),
        state.get("opponent_energy",     100),
        state.get("round",               0),
        state.get("rounds_remaining",    500),
        state.get("resource_percentile", 0.5),
    ]])

    proba = model.predict_proba(features)[0]
    return "COOPERATE" if proba[1] >= 0.5 else "DEFECT"
