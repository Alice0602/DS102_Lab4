"""Data loading and train/test split utilities."""

import os
import numpy as np
import pandas as pd


URL_RED   = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
URL_WHITE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"


def load_wine_quality(data_dir="data", combine=True, cache=True):

    os.makedirs(data_dir, exist_ok=True)
    red_path   = os.path.join(data_dir, "winequality-red.csv")
    white_path = os.path.join(data_dir, "winequality-white.csv")

    if cache and os.path.exists(red_path):
        df_red = pd.read_csv(red_path, sep=";")
    else:
        df_red = pd.read_csv(URL_RED, sep=";")
        if cache:
            df_red.to_csv(red_path, sep=";", index=False)

    if cache and os.path.exists(white_path):
        df_white = pd.read_csv(white_path, sep=";")
    else:
        df_white = pd.read_csv(URL_WHITE, sep=";")
        if cache:
            df_white.to_csv(white_path, sep=";", index=False)

    if not combine:
        return df_red, df_white

    df = pd.concat([df_red, df_white], ignore_index=True)
    feature_names = [c for c in df.columns if c != "quality"]
    X = df[feature_names].values
    y = df["quality"].values
    return X, y, feature_names


def train_test_split(X, y, test_size=0.2, random_state=42, stratify=False):
    """Simple train/test split with optional stratification."""
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    if not stratify:
        idx = rng.permutation(len(X))
        n_test = int(len(X) * test_size)
        test_idx, train_idx = idx[:n_test], idx[n_test:]
    else:
        train_idx_list, test_idx_list = [], []
        for c in np.unique(y):
            cls_idx = np.where(y == c)[0]
            rng.shuffle(cls_idx)
            n_test = int(len(cls_idx) * test_size)
            test_idx_list.append(cls_idx[:n_test])
            train_idx_list.append(cls_idx[n_test:])
        train_idx = np.concatenate(train_idx_list)
        test_idx  = np.concatenate(test_idx_list)
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]