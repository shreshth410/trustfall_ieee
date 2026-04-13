import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def train():
    # Load dataset
    # Using the absolute path you provided
    data_path = r"D:\codes\IEEE_TrustFall\TrustFall-Starter_kit\training_data.csv"
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # Features and target
    X = df.drop(columns=['optimal_response'])
    y = df['optimal_response']

    # Label Encoding for XGBoost
    print("Encoding target labels...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    # COOPERATE = 0, DEFECT = 1 (usually, based on alphabetical order)
    print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # Split for validation
    X_train, X_test, y_train, y_test = train_test_split(X.values, y_encoded, test_size=0.1, random_state=42)

    print("Training XGBoost...")
    # Using reasonable hyperparameters
    clf = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=24,
        learning_rate=0.05,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    clf.fit(X_train, y_train)

    # Validate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model and label encoder
    model_path = r"D:\codes\IEEE_TrustFall\model.pkl"
    print(f"Saving model and label mapping to {model_path}...")
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': clf,
            'label_mapping': le.classes_.tolist() # Save class names for decoding
        }, f)
    
    # Check file size
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.4f} MB")

if __name__ == "__main__":
    train()
