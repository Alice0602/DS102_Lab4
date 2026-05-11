"""
Assignment 3: Scikit-learn Decision Tree & Random Forest on Wine Quality.
Compares sklearn implementations vs custom from-scratch versions.
"""

import sys
import os
import time
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Scikit-learn
from sklearn.tree import DecisionTreeClassifier as SklearnDT
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.metrics import classification_report as sklearn_classification_report

# Custom utilities
from src.utils import load_wine_quality, train_test_split
from src.metrics import accuracy, f1_score


def main():
    print("=" * 70)
    print("ASSIGNMENT 3: Scikit-learn vs Custom DT/RF on Wine Quality")
    print("=" * 70)

    # Load data
    X, y, feature_names = load_wine_quality()
    print(f"\nDataset: {X.shape[0]:,} samples, {X.shape[1]} features ({len(set(y))} classes)")
    print(f"Classes: {sorted(set(y))}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=True
    )
    print(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

    # Hyperparameters (matching custom where possible)
    dt_params = {
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 1,
        'random_state': 42
    }
    rf_params = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'random_state': 42,
        'n_jobs': -1
    }

    models = [
        ("Sklearn DT", SklearnDT(**dt_params)),
        ("Sklearn RF", SklearnRF(**rf_params))
    ]

    print("\n" + "="*50)
    print("TRAINING & EVALUATION")
    print("="*50)

    results = {}
    for name, model in models:
        print(f"\n--- Training {name} ---")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        # Metrics
        acc_test = accuracy(y_test, y_pred_test)
        f1_macro = f1_score(y_test, y_pred_test, 'macro')
        f1_weighted = f1_score(y_test, y_pred_test, 'weighted')

        results[name] = {
            'train_time': train_time,
            'acc_test': acc_test,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }

        print(f"Train time: {train_time:.2f}s")
        print(f"Test Accuracy: {acc_test:.4f}")
        print(f"Test F1 macro: {f1_macro:.4f}")
        print(f"Test F1 weighted: {f1_weighted:.4f}")

        print("\nClassification report:")
        print(sklearn_classification_report(y_test, y_pred_test))



if __name__ == "__main__":
    main()

