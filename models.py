"""Модели-кандидаты и пространства поиска гиперпараметров."""
from __future__ import annotations

from scipy.stats import loguniform, randint
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_pipeline(name: str, seed: int) -> Pipeline:
    """Пайплайн = масштабирование + классификатор. Утечки данных невозможны:
    scaler обучается только на train-части каждого фолда."""
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "SVM (RBF)": CalibratedClassifierCV(SVC(random_state=seed), ensemble=False),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
    }
    return Pipeline([("scale", StandardScaler()), ("clf", classifiers[name])])


MODEL_NAMES = ["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"]

SEARCH_SPACES = {
    "Logistic Regression": {"clf__C": loguniform(1e-3, 1e2)},
    "SVM (RBF)": {"clf__estimator__C": loguniform(1e-1, 1e2), "clf__estimator__gamma": loguniform(1e-4, 1e-1)},
    "Random Forest": {
        "clf__n_estimators": randint(150, 500),
        "clf__max_depth": [None, 5, 8, 12, 20],
        "clf__min_samples_leaf": randint(1, 6),
    },
    "Gradient Boosting": {
        "clf__learning_rate": loguniform(1e-2, 3e-1),
        "clf__max_leaf_nodes": randint(8, 48),
        "clf__l2_regularization": loguniform(1e-3, 1e1),
    },
}
