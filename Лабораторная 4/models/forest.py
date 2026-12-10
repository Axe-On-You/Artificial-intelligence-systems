"""Random forest with bootstrap sampling and hard voting."""

from math import isqrt

import torch

from .tree import DecisionTreeClassifierManual, feature_tensor, training_tensors


class RandomForestClassifierManual:
    def __init__(
        self, n_estimators=100, *, max_features=None, max_depth=12,
        min_samples_split=2, min_samples_leaf=1, criterion="gini", seed=1107,
    ):
        if not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.tree_options = {
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "criterion": criterion,
        }
        self.seed = seed

    def fit(self, x, y):
        x, y = training_tensors(x, y)
        self.classes_ = torch.unique(y, sorted=True)
        self.n_features_in_ = x.shape[1]
        self._train_x = x.clone()
        self.trees_ = []
        self.oob_rows_ = []
        generator = torch.Generator().manual_seed(self.seed)
        n_features = isqrt(x.shape[1]) if self.max_features is None else self.max_features

        for _ in range(self.n_estimators):
            sample = torch.randint(len(x), (len(x),), generator=generator)
            absent = torch.bincount(sample, minlength=len(x)) == 0
            tree_seed = int(torch.randint(2**31, (), generator=generator))
            tree = DecisionTreeClassifierManual(
                max_features=n_features, seed=tree_seed, **self.tree_options
            )
            tree.fit(x[sample], y[sample])
            self.trees_.append(tree)
            self.oob_rows_.append(torch.where(absent)[0])

        self.feature_importances_ = self.impurity_importance()
        return self

    def impurity_importance(self, *, n_estimators=None):
        """Mean of the trees' normalized impurity reductions in a fitted prefix."""
        count = self._tree_count(n_estimators)
        importance = torch.stack([tree.feature_importances_ for tree in self.trees_[:count]]).mean(dim=0)
        total = importance.sum()
        return importance / total if total > 0 else importance

    def _tree_count(self, n_estimators):
        if not hasattr(self, "trees_"):
            raise RuntimeError("The forest must be fitted before prediction")
        count = len(self.trees_) if n_estimators is None else n_estimators
        if not isinstance(count, int) or not 1 <= count <= len(self.trees_):
            raise ValueError("n_estimators must select a nonempty prefix of the fitted forest")
        return count

    def _class_indices(self, tree, x):
        return torch.searchsorted(self.classes_, tree.predict(x))

    def predict_proba(self, x, *, n_estimators=None):
        """One unit vote per tree. Columns follow classes_."""
        count = self._tree_count(n_estimators)
        x = feature_tensor(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the training data")
        votes = torch.zeros((len(x), len(self.classes_)), dtype=torch.float64)
        rows = torch.arange(len(x))
        for tree in self.trees_[:count]:
            votes[rows, self._class_indices(tree, x)] += 1
        return votes / count

    def predict(self, x, *, n_estimators=None):
        probabilities = self.predict_proba(x, n_estimators=n_estimators)
        return self.classes_[probabilities.argmax(dim=1)]

    def oob_predict_proba(self, *, n_estimators=None):
        """Return the vote shares and number of voters for each original training row."""
        count = self._tree_count(n_estimators)
        n = len(self._train_x)
        votes = torch.zeros((n, len(self.classes_)), dtype=torch.float64)
        voters = torch.zeros(n, dtype=torch.long)
        for tree, rows in zip(self.trees_[:count], self.oob_rows_[:count]):
            if len(rows):
                votes[rows, self._class_indices(tree, self._train_x[rows])] += 1
                voters[rows] += 1
        # A row with zero voters has no OOB prediction (0 / 0 gives NaN).
        return votes / voters[:, None], voters
