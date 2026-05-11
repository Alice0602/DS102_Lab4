"""Assignment 2: Train & evaluate Random Forest on Wine Quality."""

import sys
import os
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_wine_quality, train_test_split
from src.metrics import classification_report, f1_score, accuracy
from src.random_forest import RandomForestClassifier


def main():
    print("=" * 60)
    print("ASSIGNMENT 2: Random Forest on Wine Quality")
    print("=" * 60)

    # Load data
    X, y, feature_names = load_wine_quality()
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=True
    )
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    # Train
    print("\nTraining Random Forest (200 trees)...")
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print(f"Training time: {time.time() - t0:.1f}s")

    # Evaluate
    y_pred_train = clf.predict(X_train)
    y_pred_test_hard = clf.predict(X_test)

    print("\n--- Training Performance ---")
    print(f"Accuracy    : {accuracy(y_train, y_pred_train):.4f}")
    print(f"F1 macro    : {f1_score(y_train, y_pred_train, 'macro'):.4f}")
    print(f"F1 weighted : {f1_score(y_train, y_pred_train, 'weighted'):.4f}")

    print("\n--- Test Performance (HARD voting) ---")
    print(f"Accuracy    : {accuracy(y_test, y_pred_test_hard):.4f}")
    print(f"F1 macro    : {f1_score(y_test, y_pred_test_hard, 'macro'):.4f}")
    print(f"F1 weighted : {f1_score(y_test, y_pred_test_hard, 'weighted'):.4f}")
    
    print("\n--- Test Performance (HARD voting) ---")
    print(classification_report(y_test, y_pred_test_hard))

if __name__ == "__main__":
    main()