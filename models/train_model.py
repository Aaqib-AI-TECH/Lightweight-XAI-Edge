"""
Train a RandomForest classifier for IoT intrusion detection.
Produces a trained model and test set for explainability benchmarking.
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate_synthetic_data import generate_synthetic_iot_data, get_feature_names


def train_and_save(n_samples=5000, random_state=42):
    """Train RandomForest, save model, scaler, and test data."""
    
    print("=" * 60)
    print("STEP 1: Training IoT Intrusion Detection Model")
    print("=" * 60)
    
    # Generate data
    df = generate_synthetic_iot_data(n_samples=n_samples, random_state=random_state)
    feature_names = get_feature_names()
    
    X = df[feature_names].values
    y = df['label'].values
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel: RandomForest (100 trees, max_depth=15)")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Malicious']))
    
    # Save artefacts
    os.makedirs("results", exist_ok=True)
    joblib.dump(model, "results/rf_model.joblib")
    joblib.dump(scaler, "results/scaler.joblib")
    np.save("results/X_test.npy", X_test_scaled)
    np.save("results/X_train_bg.npy", X_train_scaled)
    np.save("results/y_test.npy", y_test)
    
    print(f"\nSaved: model, scaler, test data to results/")
    
    return model, scaler, X_train_scaled, X_test_scaled, y_test, feature_names


if __name__ == "__main__":
    train_and_save()
