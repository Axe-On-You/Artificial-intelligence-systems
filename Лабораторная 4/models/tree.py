"""Binary trees for numerical features, with exhaustive split search."""

from dataclasses import dataclass

import torch


@dataclass
class TreeNode:
    value: torch.Tensor
    feature: int | None = None
    threshold: float = 0.0
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def feature_tensor(x):
    x = torch.as_tensor(x, dtype=torch.float64, device="cpu").detach()
    if x.ndim != 2 or x.shape[1] == 0 or not torch.isfinite(x).all():
        raise ValueError("X must be a finite matrix with at least one feature")
    return x


def training_tensors(x, y, *, target_dtype=None):
    x = feature_tensor(x)
    y = torch.as_tensor(y, device="cpu", dtype=target_dtype).detach()
    if y.ndim != 1 or len(y) != len(x) or len(y) == 0 or not torch.isfinite(y).all():
        raise ValueError("y must be a finite, nonempty vector with one value per row of X")
    return x, y


class _DecisionTree:
    def __init__(
        self, *, max_depth=12, min_samples_split=2, min_samples_leaf=1,
        max_features=None, seed=1107,
    ):
        if not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2")
        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def _fit(self, x, y):
        self.n_features_in_ = x.shape[1]
        if self.max_features is not None and (
            not isinstance(self.max_features, int) or not 1 <= self.max_features <= self.n_features_in_
        ):
            raise ValueError("max_features must be between 1 and the number of features")
        generator = torch.Generator().manual_seed(self.seed)
        gains = torch.zeros(self.n_features_in_, dtype=x.dtype)
        self.root_ = self._grow(x, y, depth=0, generator=generator, gains=gains)
        total_gain = gains.sum()
        self.feature_importances_ = gains / total_gain if total_gain > 0 else gains
        return self

    def _grow(self, x, y, depth, generator, gains):
        value, impurity = self._leaf_statistics(y)
        node = TreeNode(value)
        if (
            depth >= self.max_depth
            or len(y) < max(self.min_samples_split, 2 * self.min_samples_leaf)
            or impurity <= 0
        ):
            return node

        split = self._best_split(x, y, impurity, generator)
        if split is None:
            return node

        node.feature, node.threshold, gain = split
        left = x[:, node.feature] <= node.threshold
        gains[node.feature] += len(y) * gain
        node.left = self._grow(x[left], y[left], depth + 1, generator, gains)
        node.right = self._grow(x[~left], y[~left], depth + 1, generator, gains)
        return node

    def _best_split(self, x, y, impurity, generator):
        features = torch.arange(self.n_features_in_)
        if self.max_features is not None and self.max_features < self.n_features_in_:
            features = torch.randperm(self.n_features_in_, generator=generator)[:self.max_features]
            features = features.sort().values

        # Each row of sorted_x describes one feature. Candidate i cuts after position i.
        sorted_x, order = x[:, features].T.sort(dim=1, stable=True)
        left_size = torch.arange(1, len(y), dtype=x.dtype)
        valid = (
            (sorted_x[:, :-1] < sorted_x[:, 1:])
            & (left_size >= self.min_samples_leaf)
            & (len(y) - left_size >= self.min_samples_leaf)
        )
        if not valid.any():
            return None

        weighted = self._weighted_child_impurity(y[order], left_size)
        weighted = weighted.masked_fill(~valid, torch.inf)
        feature_row, cut = divmod(int(weighted.argmin()), len(y) - 1)
        gain = float(impurity - weighted[feature_row, cut])
        if gain <= 64 * torch.finfo(x.dtype).eps * float(impurity):
            return None

        lower = float(sorted_x[feature_row, cut])
        upper = float(sorted_x[feature_row, cut + 1])
        threshold = lower / 2 + upper / 2
        # The comparison must preserve the partition even between adjacent floats.
        if not lower <= threshold < upper:
            threshold = lower
        return int(features[feature_row]), threshold, gain

    def _predict_leaves(self, x):
        if not hasattr(self, "root_"):
            raise RuntimeError("The tree must be fitted before prediction")
        x = feature_tensor(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the training data")

        out = torch.empty((len(x), *self.root_.value.shape), dtype=self.root_.value.dtype)
        stack = [(self.root_, torch.arange(len(x)))]
        while stack:
            node, rows = stack.pop()
            if len(rows) == 0:
                continue
            if node.feature is None:
                out[rows] = node.value
            else:
                left = x[rows, node.feature] <= node.threshold
                stack.append((node.right, rows[~left]))
                stack.append((node.left, rows[left]))
        return out


class DecisionTreeClassifierManual(_DecisionTree):
    def __init__(self, *, criterion="gini", **tree_options):
        super().__init__(**tree_options)
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion

    def fit(self, x, y):
        x, y = training_tensors(x, y)
        self.classes_, codes = torch.unique(y, sorted=True, return_inverse=True)
        indicators = (codes[:, None] == torch.arange(len(self.classes_))).to(x.dtype)
        return self._fit(x, indicators)

    def _impurity(self, probabilities):
        if self.criterion == "gini":
            return 1 - probabilities.square().sum(dim=-1)
        log_p = probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log2()
        return -(probabilities * log_p).sum(dim=-1)

    def _leaf_statistics(self, y):
        probabilities = y.mean(dim=0)
        return probabilities, self._impurity(probabilities)

    def _weighted_child_impurity(self, sorted_y, left_size):
        prefix_counts = sorted_y.cumsum(dim=1)
        left_counts = prefix_counts[:, :-1]
        right_counts = prefix_counts[:, -1:] - left_counts
        n = sorted_y.shape[1]
        right_size = n - left_size
        left_impurity = self._impurity(left_counts / left_size[:, None])
        right_impurity = self._impurity(right_counts / right_size[:, None])
        return (left_size * left_impurity + right_size * right_impurity) / n

    def predict_proba(self, x):
        """Columns follow classes_; values are the class frequencies in the leaf."""
        return self._predict_leaves(x)

    def predict(self, x):
        probabilities = self.predict_proba(x)
        return self.classes_[probabilities.argmax(dim=1)]


class DecisionTreeRegressorManual(_DecisionTree):
    def fit(self, x, y):
        x, y = training_tensors(x, y, target_dtype=torch.float64)
        return self._fit(x, y)

    def _leaf_statistics(self, y):
        mean = y.mean()
        return mean, (y - mean).square().mean()

    def _weighted_child_impurity(self, sorted_y, left_size):
        # Centering the target around a common mean reduces cancellation.
        centered = sorted_y - sorted_y.mean(dim=1, keepdim=True)
        prefix_sum = centered.cumsum(dim=1)
        prefix_square = centered.square().cumsum(dim=1)
        left_sum = prefix_sum[:, :-1]
        left_square = prefix_square[:, :-1]
        right_sum = prefix_sum[:, -1:] - left_sum
        right_square = prefix_square[:, -1:] - left_square
        n = sorted_y.shape[1]
        left_sse = (left_square - left_sum.square() / left_size).clamp_min(0)
        right_sse = (right_square - right_sum.square() / (n - left_size)).clamp_min(0)
        return (left_sse + right_sse) / n

    def predict(self, x):
        return self._predict_leaves(x)
