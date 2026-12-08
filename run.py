"""ML Arena — точка входа: python run.py

Пайплайн: данные -> сравнение моделей (CV) -> тюнинг лучшей -> тест -> дашборд -> сохранение.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib

from config import Config
from data import load_data, split_data
from evaluation import bootstrap_ci, compare_models, test_metrics, tune_model
from models import MODEL_NAMES, make_pipeline
from visuals import build_dashboard

log = logging.getLogger("ml")


def main() -> None:
    parser = argparse.ArgumentParser(description="ML-пайплайн для табличной классификации")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iters", type=int, default=25, help="итераций случайного поиска")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(message)s", datefmt="%H:%M:%S")
    cfg = Config(seed=args.seed, search_iterations=args.iters)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    log.info("Данные: train=%d, test=%d, признаков=%d", len(X_train), len(X_test), X.shape[1])

    cv_table = compare_models(X_train, y_train, cfg)
    log.info("Сравнение моделей (CV, %d фолдов):\n%s", cfg.cv_folds,
             cv_table.round(4).to_string())
    best_name = cv_table.index[0]
    log.info("Лучшая модель: %s", best_name)

    search = tune_model(best_name, X_train, y_train, cfg)
    log.info("Тюнинг: CV %s %.4f -> %.4f", cfg.primary_metric,
             cv_table.loc[best_name, f"{cfg.primary_metric}_mean"], search.best_score_)
    log.info("Лучшие параметры: %s", {k.replace("clf__", ""): round(float(v), 4) if hasattr(v, "__float__") and not isinstance(v, bool) else v
                                      for k, v in search.best_params_.items()})

    fitted = {n: make_pipeline(n, cfg.seed).fit(X_train, y_train) for n in MODEL_NAMES}
    fitted[best_name] = search.best_estimator_

    metrics = test_metrics(fitted[best_name], X_test, y_test)
    lo, hi = bootstrap_ci(fitted[best_name], X_test, y_test, cfg)
    log.info("TEST: %s", " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    log.info("TEST ROC-AUC 95%% CI: [%.4f, %.4f]", lo, hi)

    build_dashboard(cv_table, fitted, best_name, X_test, y_test,
                    cfg.output_dir / "dashboard.png", cfg.seed)
    joblib.dump(fitted[best_name], cfg.output_dir / "best_model.joblib")
    (cfg.output_dir / "metrics.json").write_text(json.dumps(
        {"model": best_name, "test": metrics, "roc_auc_ci95": [lo, hi],
         "best_params": {k: (float(v) if isinstance(v, float) else v)
                         for k, v in search.best_params_.items()}},
        indent=2, ensure_ascii=False, default=str))
    log.info("Готово за %.1f c. Артефакты сохранены в: %s", time.perf_counter() - t0, cfg.output_dir)


if __name__ == "__main__":
    main()
