"""Единая конфигурация проекта: все «магические числа» живут здесь."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    search_iterations: int = 25
    primary_metric: str = "roc_auc"
    output_dir: Path = Path(".")
