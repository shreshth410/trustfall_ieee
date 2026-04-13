"""
XGBoost Agent Template
--------------------------
"""

import pickle
import numpy as np
import os
import warnings

# Silence common sklearn/xgboost warnings for a cleaner console
warnings.filterwarnings("ignore", category=UserWarning)

# Global model data storage
model_data = None


def initialize():
    """
    Runs once before the first round.
    Loads the XGBoost model and label mapping from the model file.
    """
    global model_data
    # Using your preferred absolute path
    model_path = r"D:\codes\IEEE_TrustFall\model.pkl"
    
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            # model.pkl contains a dict: {'model': clf, 'label_mapping': [...]}
            model_data = pickle.load(f)


def decide(state: dict) -> str:
    """
    Main decision function. called every round.
    """
    global model_data
    
    # 1. Fallback / Lazy loading if initialize wasn't called
    if model_data is None:
        model_path = r"D:\codes\IEEE_TrustFall\model.pkl"
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                model_data = pickle.load(f)
        else:
            # Basic fallback if model file is missing
            return "COOPERATE" if state.get("cooperation_trend", 0.5) > 0.5 else "DEFECT"

    # 2. Extract model and labels from our data dictionary
    model = model_data['model']
    labels = model_data.get('label_mapping', ["COOPERATE", "DEFECT"])

    # 3. Extract features in the exact order used during training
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

    # 4. Prepare for prediction
    features_arr = np.array(features).reshape(1, -1)
    
    # 5. Predict numeric index (0 or 1) and map back to string label
    prediction_idx = model.predict(features_arr)[0]
    return labels[int(prediction_idx)]
