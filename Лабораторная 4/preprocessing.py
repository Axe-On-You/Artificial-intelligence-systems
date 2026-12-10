"""Read the course data and prepare CPU tensors."""

from pathlib import Path

import pandas as pd
import torch


CONCRETE_COLUMNS = [
    "Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
    "Coarse Aggregate", "Fine Aggregate", "Age", "Concrete compressive strength",
]


def load_wine(data_dir="data"):
    """Read the white wine CSV with its original semicolon delimiter."""
    return pd.read_csv(Path(data_dir) / "winequality-white.csv", sep=";")


def load_concrete(data_dir="data"):
    """Read the original UCI workbook and shorten its column headers."""
    frame = pd.read_excel(Path(data_dir) / "Concrete_Data.xls", engine="xlrd")
    frame.columns = CONCRETE_COLUMNS
    return frame


def select_xy(frame, target, *, classification=False):
    """Drop exact rows repeated after their first occurrence and separate X from y."""
    samples = frame.drop_duplicates()
    features = samples.drop(columns=target)
    x = torch.tensor(features.to_numpy(), dtype=torch.float64)
    y_dtype = torch.long if classification else torch.float64
    y = torch.tensor(samples[target].to_numpy(), dtype=y_dtype)
    return x, y, list(features.columns)
