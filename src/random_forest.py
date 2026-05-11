import numpy as np
from collections import Counter
from .decision_tree import DecisionTreeClassifier

class RandomForestClassifier:
    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        bootstrap=True,
        random_state=None,
        n_jobs=None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.trees = []

    def _resolve_max_features(self, n_features):
        if self.max_features == 'sqrt':
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == 'log2':
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, int):
            return min(n_features, self.max_features)
        if self.max_features is None:
            return n_features
        raise ValueError("max_features must be 'sqrt', 'log2', int, or None")

    def bootstrap_sample(self, X, y, rng):
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        n_features = X.shape[1]
        n_feats_per_split = self._resolve_max_features(n_features)
        rng = np.random.RandomState(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            # Bootstrap sampling
            if self.bootstrap:
                X_boot, y_boot = self.bootstrap_sample(X, y, rng)
            else:
                X_boot, y_boot = X, y

            tree_seed = rng.randint(0, 2**31 - 1)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                n_features=n_feats_per_split,
                random_state=tree_seed
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)

        return np.array([self._most_common_label(pred) for pred in tree_preds])