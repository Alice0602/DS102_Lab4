"""Classification metrics implemented from scratch using NumPy."""

import numpy as np


def accuracy(y_true, y_pred):
    """Accuracy = correct predictions / total."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean(y_true == y_pred)


def f1_score(y_true, y_pred, average="macro"):
    """Compute F1 score. Average can be 'macro', 'weighted', or None."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))

    f1s, supports = [], []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        f1s.append(f1)
        supports.append(np.sum(y_true == c))

    f1s = np.array(f1s)
    supports = np.array(supports)

    if average == "macro":
        return float(f1s.mean())
    if average == "weighted":
        return float(np.sum(f1s * supports) / supports.sum())
    if average is None:
        return dict(zip(classes.tolist(), f1s.tolist()))
    raise ValueError("average must be 'macro', 'weighted', or None")

def classification_report(y_true, y_pred):
    """Pretty-printed per-class precision/recall/F1 table."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))

    lines = [f"{'class':>8} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}"]
    lines.append("-" * 52)
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = np.sum(y_true == c)
        lines.append(f"{c:>8} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {support:>10d}")

    lines.append("")
    lines.append(f"accuracy     : {accuracy(y_true, y_pred):.4f}")
    lines.append(f"f1 macro     : {f1_score(y_true, y_pred, 'macro'):.4f}")
    lines.append(f"f1 weighted  : {f1_score(y_true, y_pred, 'weighted'):.4f}")
    return "\n".join(lines)