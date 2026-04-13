"""
Participant Agent Template
--------------------------
You must implement the `decide(state)` function.

Return ONLY:
- "COOPERATE"
- "DEFECT"
"""

# Global variables (optional)
# Use this to store models or state across rounds
model = None


def initialize():
    """
    Optional: Runs once before the first round.
    Use this to load models or set up state.
    """
    global model
    import pickle
    import os
    model_path = r"D:\codes\IEEE_TrustFall\model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)


def decide(state: dict) -> str:
    """
    Main decision function. Uses the ML model to predict the next action.
    """
    import pickle
    import numpy as np
    import os
    
    global model
    
    # Load model if not already loaded (fallback for environments that skip initialize)
    if model is None:
        model_path = r"D:\codes\IEEE_TrustFall\model.pkl"
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        else:
            # Fallback strategy
            return "COOPERATE" if state.get("cooperation_trend", 0.5) > 0.5 else "DEFECT"

    # Feature extraction (must match training order)
    features = [
        state.get("aggression_score", 0.0),
        state.get("cooperation_trend", 0.0),
        state.get("volatility", 0.0),
        state.get("noisy_reputation", 0.0),
        state.get("opponent_energy", 100),
        state.get("round", 0),
        state.get("rounds_remaining", 500),
        state.get("resource_percentile", 0.0)
    ]

    features_arr = np.array(features).reshape(1, -1)
    return model.predict(features_arr)[0]