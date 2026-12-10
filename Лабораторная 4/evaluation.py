"""Metrics computed directly in PyTorch."""

import torch


def confusion_matrix(y_true, y_pred, labels):
    """Rows are actual classes. Columns are predicted classes in the same order."""
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)
    labels = torch.as_tensor(labels).contiguous()
    if y_true.ndim != 1 or y_pred.shape != y_true.shape or len(y_true) == 0:
        raise ValueError("Expected two nonempty aligned label vectors")
    if labels.ndim != 1 or len(labels) == 0 or (labels[1:] <= labels[:-1]).any():
        raise ValueError("labels must be a nonempty vector of strictly increasing values")
    actual = torch.searchsorted(labels, y_true.contiguous())
    predicted = torch.searchsorted(labels, y_pred.contiguous())
    n = len(labels)
    if not torch.isin(y_true, labels).all() or not torch.isin(y_pred, labels).all():
        raise ValueError("A label is missing from the given class list")
    return torch.bincount(actual * n + predicted, minlength=n * n).reshape(n, n)


def classification_metrics(y_true, y_pred, labels):
    matrix = confusion_matrix(y_true, y_pred, labels)
    true_positive = matrix.diagonal()
    # Row counts are TP + FN and column counts are TP + FP.
    class_total = matrix.sum(dim=1) + matrix.sum(dim=0)
    class_f1 = 2 * true_positive / class_total.clamp_min(1).to(torch.float64)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum().to(torch.float64)),
        "macro_f1": float(class_f1.mean()),
    }


def _residual(y_true, y_pred):
    actual = torch.as_tensor(y_true, dtype=torch.float64)
    predicted = torch.as_tensor(y_pred, dtype=torch.float64)
    if actual.ndim != 1 or predicted.shape != actual.shape or len(actual) == 0:
        raise ValueError("Expected two nonempty aligned target vectors")
    return actual, actual - predicted


def rmse(y_true, y_pred):
    _, residual = _residual(y_true, y_pred)
    return float(residual.square().mean().sqrt())


def regression_metrics(y_true, y_pred):
    actual, residual = _residual(y_true, y_pred)
    sse = residual.square().sum()
    sst = (actual - actual.mean()).square().sum()
    return {
        "mae": float(residual.abs().mean()),
        "rmse": float((sse / len(actual)).sqrt()),
        "r2": float(1 - sse / sst) if sst > 0 else float("nan"),
    }
