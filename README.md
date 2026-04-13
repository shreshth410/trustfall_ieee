# 🤝 Trust Fall — Prisoner's Dilemma Agent

> **An ML-powered decision agent for the IEEE TechWeek Prisoner's Dilemma Tournament.**

![Tournament Banner](https://img.shields.io/badge/Competition-IEEE_TechWeek-blue?style=for-the-badge)
![Agent Type](https://img.shields.io/badge/Agent-XGBoost_ML-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Tournament_Ready-green?style=for-the-badge)

## 📖 Overview

"Trust Fall" is a high-stakes Iterated Prisoner's Dilemma tournament. Agents must decide whether to **COOPERATE** or **DEFECT** based on noisy, incomplete statistical profiles of their opponents. This project implements a machine learning-driven strategy using **XGBoost** to predict optimal responses against a variety of built-in bots and other competitors.

---

## 🧠 Strategy & Machine Learning

Our agent utilizes a Gradient Boosted Decision Tree (XGBoost) model trained on over 54,000 game states.

### Feature Engineering
The model analyzes the following features from the game state:
- **Aggression Score**: Lifetime defect rate of the opponent.
- **Cooperation Trend**: Recent behavior (last 10 rounds).
- **Volatility**: Frequency of the opponent switching tactics.
- **Noisy Reputation**: A global estimate of the opponent's trustworthiness.
- **Rounds Remaining**: Used to adapt strategy for the "End Game" phase.
- **Resource Percentile**: Our current ranking in the tournament.

### The Model
- **Algorithm**: XGBoost Classifier
- **Hyperparameters**: Optimized for deep tree depth (24) to capture complex behavioral interactions.
- **Training Data**: Provided tournament dataset containing encounters with diverse bot archetypes (TitForTat, Pavlov, GrimTrigger, etc.).

---

## 🛠️ Technical Implementation

### File Structure
- `my_agent.py`: The entry point for the tournament. Loads the pickled model and executes the `decide()` function.
- `train_model.py`: Training pipeline using scikit-learn and XGBoost.
- `model.pkl`: Serialized model data containing both the XGBoost classifier and label mappings.
- `TrustFall-Starter_kit/`: Official competition materials and local testing harness.

### Key Components
```python
def decide(state: dict) -> str:
    # 1. Extract features from state
    # 2. Predict using pre-loaded XGBoost model
    # 3. Handle fallbacks for noisy/missing data
    return model.predict(features)
```

---

## 🚀 Setup & Usage

### Prerequisites
Ensure you have the required dependencies installed:
```bash
pip install pandas numpy xgboost scikit-learn
```

### Training the Model
If you wish to retrain the agent with new data or hyperparameter tweaks:
```bash
python train_model.py
```

### Local Validation
Run the official tournament harness to verify agent performance:
```bash
python TrustFall-Starter_kit/test_local.py
```

---

## 🎮 Game Mechanics (The Payoff Matrix)

| Your Action | Opponent's Action | Your Gain | Opponent's Gain |
| :--- | :--- | :--- | :--- |
| **COOPERATE** | **COOPERATE** | +3 | +3 |
| **COOPERATE** | **DEFECT** | 0 | +5 |
| **DEFECT** | **COOPERATE** | +5 | 0 |
| **DEFECT** | **DEFECT** | +1 | +1 |

### Tournament Rules
- **Duration**: ~500 rounds per match.
- **Strikes**: 5 timeouts lead to forced cooperation.
- **Resources**: 512MB RAM, 1 CPU Core.
- **Drift Event**: Opponents may change behavior mid-game—the model is designed to handle this through dynamic feature weighting.

---

## 🏆 Acknowledgments
Developed for the **IEEE TechWeek Prisoner's Dilemma Tournament**.
