"""Красивый дашборд с результатами в тёмной теме."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, auc, precision_recall_curve,
                             roc_curve)

BG, PANEL, FG, GRID = "#0f111a", "#171a29", "#e6e8f0", "#2a2f45"
PALETTE = ["#7aa2f7", "#bb9af7", "#9ece6a", "#f7768e", "#e0af68"]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "axes.titlecolor": FG, "text.color": FG,
        "xtick.color": FG, "ytick.color": FG, "grid.color": GRID,
        "axes.grid": True, "grid.alpha": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
        "axes.titlesize": 12, "legend.facecolor": PANEL, "legend.edgecolor": GRID,
    })


def build_dashboard(cv_table, fitted: dict, best_name: str, X_test, y_test,
                    out_path: Path, seed: int = 42) -> None:
    _style()
    fig = plt.figure(figsize=(18, 10.5))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.28)
    fig.suptitle("ML Arena · битва моделей", fontsize=20, fontweight="bold", y=0.98)

    # 1. Результаты кросс-валидации
    ax = fig.add_subplot(gs[0, 0])
    names = list(cv_table.index)[::-1]
    means = cv_table["roc_auc_mean"].loc[names]
    stds = cv_table["roc_auc_std"].loc[names]
    colors = [PALETTE[2] if n == best_name else PALETTE[0] for n in names]
    ax.barh(names, means, xerr=stds, color=colors, ecolor=FG, capsize=4, height=0.6)
    ax.set_xlim(max(0.9, means.min() - 0.03), 1.0)
    left = ax.get_xlim()[0]
    for i, v in enumerate(means):
        ax.text(left + 0.001, i, f"{v:.3f}", va="center", ha="left", color=BG, fontweight="bold")
    ax.set_title("ROC-AUC на кросс-валидации"); ax.grid(axis="y", visible=False)

    # 2. ROC-кривые на тесте
    ax = fig.add_subplot(gs[0, 1])
    for color, (name, model) in zip(PALETTE, fitted.items()):
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        lw = 3 if name == best_name else 1.6
        ax.plot(fpr, tpr, color=color, lw=lw, label=f"{name} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GRID)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.set_title("ROC-кривые (test)"); ax.legend(loc="lower right", fontsize=8)

    # 3. Матрица ошибок лучшей модели
    ax = fig.add_subplot(gs[0, 2])
    best = fitted[best_name]
    ConfusionMatrixDisplay.from_estimator(
        best, X_test, y_test, ax=ax, cmap="viridis", colorbar=False,
        display_labels=["malignant", "benign"])
    ax.grid(False); ax.set_title(f"Confusion matrix · {best_name}")

    # 4. Precision-Recall
    ax = fig.add_subplot(gs[1, 0])
    proba = best.predict_proba(X_test)[:, 1]
    p, r, _ = precision_recall_curve(y_test, proba)
    ax.plot(r, p, color=PALETTE[1], lw=3); ax.fill_between(r, p, alpha=0.15, color=PALETTE[1])
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0.8, 1.01))
    ax.set_title("Precision–Recall")

    # 5. Калибровка
    ax = fig.add_subplot(gs[1, 1])
    frac, mean_pred = calibration_curve(y_test, proba, n_bins=6, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color=GRID, label="идеал")
    ax.plot(mean_pred, frac, "o-", color=PALETTE[4], lw=2.5, label="модель")
    ax.set(xlabel="Предсказанная вероятность", ylabel="Доля положительных")
    ax.set_title("Калибровка вероятностей"); ax.legend()

    # 6. Важность признаков
    ax = fig.add_subplot(gs[1, 2])
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=15, random_state=seed, n_jobs=-1)
    top = np.argsort(imp.importances_mean)[-10:]
    ax.barh(X_test.columns[top], imp.importances_mean[top],
            xerr=imp.importances_std[top], color=PALETTE[3], ecolor=FG, capsize=3)
    ax.set_title("Топ-10 признаков (permutation)"); ax.grid(axis="y", visible=False)

    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
