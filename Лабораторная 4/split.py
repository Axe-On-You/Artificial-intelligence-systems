"""Reproducible splits for classification and grouped regression."""

import torch


def _partition(indices, train_size, val_size, generator):
    randomized = indices[torch.randperm(len(indices), generator=generator)]
    train_end = int(len(indices) * train_size)
    val_end = train_end + int(len(indices) * val_size)
    parts = randomized[:train_end], randomized[train_end:val_end], randomized[val_end:]
    if any(len(part) == 0 for part in parts):
        raise ValueError("Too few rows or groups for three nonempty parts")
    return parts


def _generator(train_size, val_size, seed):
    if train_size <= 0 or val_size <= 0 or train_size + val_size >= 1:
        raise ValueError("All three fractions must be positive")
    return torch.Generator().manual_seed(seed)


def stratified_split_indices(y, *, train_size=0.6, val_size=0.2, seed=1107):
    """Split each class separately, then shuffle the merged parts."""
    generator = _generator(train_size, val_size, seed)
    strata = [
        _partition(torch.where(y == label)[0], train_size, val_size, generator)
        for label in torch.unique(y, sorted=True)
    ]
    parts = [torch.cat(stratum_parts) for stratum_parts in zip(*strata)]
    return tuple(part[torch.randperm(len(part), generator=generator)] for part in parts)


def grouped_split_indices(x, *, train_size=0.6, val_size=0.2, seed=1107):
    """Keep rows with exactly the same features together, regardless of target."""
    groups, inverse = torch.unique(x, dim=0, sorted=True, return_inverse=True)
    generator = _generator(train_size, val_size, seed)
    parts = _partition(torch.arange(len(groups)), train_size, val_size, generator)
    return tuple(torch.where(torch.isin(inverse, part))[0] for part in parts)
