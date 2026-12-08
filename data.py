"""Загрузка и разбиение данных."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from config import Config


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Датасет по раку молочной железы: 569 объектов, 30 числовых признаков."""
    bunch = load_breast_cancer(as_frame=True)
    return bunch.data, bunch.target.rename("malignant_is_0")


def split_data(X: pd.DataFrame, y: pd.Series, cfg: Config):
    """Стратифицированное разбиение: доли классов сохраняются в train и test."""
    return train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )
