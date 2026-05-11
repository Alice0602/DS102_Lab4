"""Assignment 1: Train & evaluate Decision Tree on Wine Quality."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decision_tree import DecisionTreeClassifier
from src.utils import load_wine_quality, train_test_split
from src.metrics import classification_report, f1_score, accuracy



def main():
    print("=" * 60)
    print("ASSIGNMENT 1: Decision Tree on Wine Quality")
    print("=" * 60)

    # Load data
    X, y, feature_names = load_wine_quality()
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_names}")
    print(f"Classes : {sorted(set(y))}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=True
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

    # Train
    print("\nTraining Decision Tree...")
    clf = DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=1,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print("Training complete.")

    # Evaluate
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    print("\n--- Training Performance ---")
    print(f"Accuracy    : {accuracy(y_train, y_pred_train):.4f}")
    print(f"F1 macro    : {f1_score(y_train, y_pred_train, 'macro'):.4f}")
    print(f"F1 weighted : {f1_score(y_train, y_pred_train, 'weighted'):.4f}")

    print("\n--- Test Performance ---")
    print(classification_report(y_test, y_pred_test))

if __name__ == "__main__":
    main()