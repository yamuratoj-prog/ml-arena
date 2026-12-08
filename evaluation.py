"""Кросс-валидация, подбор гиперпараметров и итоговые метрики."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate)

from config import Config
from models import MODEL_NAMES, SEARCH_SPACES, make_pipeline

CV_SCORING = {"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"}


def compare_models(X, y, cfg: Config) -> pd.DataFrame:
    """Честное сравнение всех моделей по стратифицированной k-fold CV."""
    cv = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    rows = []
    for name in MODEL_NAMES:
        res = cross_validate(make_pipeline(name, cfg.seed), X, y, cv=cv,
                             scoring=CV_SCORING, n_jobs=-1)
        row = {"model": name}
        for m in CV_SCORING:
            row[f"{m}_mean"] = res[f"test_{m}"].mean()
            row[f"{m}_std"] = res[f"test_{m}"].std()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values(f"{cfg.primary_metric}_mean", ascending=False)


def tune_model(name: str, X, y, cfg: Config) -> RandomizedSearchCV:
    """Рандомизированный поиск гиперпараметров лучшей модели."""
    cv = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    search = RandomizedSearchCV(
        make_pipeline(name, cfg.seed), SEARCH_SPACES[name],
        n_iter=cfg.search_iterations, scoring=cfg.primary_metric,
        cv=cv, n_jobs=-1, random_state=cfg.seed, refit=True,
    )
    return search.fit(X, y)


def test_metrics(model, X_test, y_test) -> dict[str, float]:
    """Метрики на отложенной тестовой выборке."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }


def bootstrap_ci(model, X_test, y_test, cfg: Config, n: int = 1000) -> tuple[float, float]:
    """95% доверительный интервал для ROC-AUC методом бутстрепа."""
    rng = np.random.default_rng(cfg.seed)
    proba = model.predict_proba(X_test)[:, 1]
    y = np.asarray(y_test)
    scores = []
    while len(scores) < n:
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(roc_auc_score(y[idx], proba[idx]))
    return tuple(np.percentile(scores, [2.5, 97.5]))
