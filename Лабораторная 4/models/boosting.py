"""Gradient boosting for the squared-error loss."""

import torch

from .tree import DecisionTreeRegressorManual, feature_tensor, training_tensors


class GradientBoostingRegressorManual:
    def __init__(
        self, n_estimators=100, *, learning_rate=0.1, max_depth=3,
        min_samples_split=2, min_samples_leaf=4,
    ):
        if not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.tree_options = {
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
        }

    def fit(self, x, y):
        x, y = training_tensors(x, y, target_dtype=torch.float64)
        self.n_features_in_ = x.shape[1]
        self.initial_prediction_ = float(y.mean())
        prediction = torch.full_like(y, self.initial_prediction_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            residual = y - prediction
            tree = DecisionTreeRegressorManual(**self.tree_options).fit(x, residual)
            prediction += self.learning_rate * tree.predict(x)
            self.trees_.append(tree)
        return self

    def staged_predict(self, x, *, n_estimators=None):
        """Yield predictions at stage zero and after every fitted tree in the prefix."""
        if not hasattr(self, "trees_"):
            raise RuntimeError("The ensemble must be fitted before prediction")
        x = feature_tensor(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the training data")
        count = len(self.trees_) if n_estimators is None else n_estimators
        if not isinstance(count, int) or not 0 <= count <= len(self.trees_):
            raise ValueError("n_estimators must select a prefix of the fitted ensemble")

        prediction = torch.full((len(x),), self.initial_prediction_, dtype=x.dtype)
        yield prediction
        for tree in self.trees_[:count]:
            prediction = prediction + self.learning_rate * tree.predict(x)
            yield prediction

    def predict(self, x, *, n_estimators=None):
        for prediction in self.staged_predict(x, n_estimators=n_estimators):
            pass
        return prediction
