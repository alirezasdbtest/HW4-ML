from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import learning_curve


def _save_figure(fig, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


def _plot_leaderboard(result, output_dir, top_n=8):
    table = result.leaderboard.head(top_n).copy()
    labels = [
        f"{row['Model']}\n{str(row['Parameters'])[:48]}"
        for _, row in table.iterrows()
    ]
    scores = table["CV Mean Score"].to_numpy(dtype=float)
    errors = table["CV Std"].to_numpy(dtype=float)
    if result.task == "regression":
        scores = -scores
        ylabel = "Cross-validation MSE (lower is better)"
    else:
        ylabel = str(table.iloc[0]["Scoring"])
    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(table))
    ax.barh(positions, scores, xerr=errors, capsize=4)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(ylabel)
    ax.set_title(f"{result.task.title()} Model Selection Leaderboard")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save_figure(fig, output_dir, f"{result.task}_leaderboard.png")


def _plot_learning_curve(result, X_train, y_train, output_dir, cv=5, random_state=42):
    scoring = "neg_mean_squared_error" if result.task == "regression" else "f1"
    sizes, train_scores, validation_scores = learning_curve(
        result.best_estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 5),
        shuffle=True,
        random_state=random_state,
        n_jobs=None
    )
    if result.task == "regression":
        train_scores = -train_scores
        validation_scores = -validation_scores
        ylabel = "MSE (lower is better)"
    else:
        ylabel = "F1 score (higher is better)"
    train_mean = train_scores.mean(axis=1)
    validation_mean = validation_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    validation_std = validation_scores.std(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, train_mean, marker="o", label="Training")
    ax.plot(sizes, validation_mean, marker="o", label="Cross-validation")
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.fill_between(sizes, validation_mean - validation_std, validation_mean + validation_std, alpha=0.15)
    ax.set_xlabel("Number of Training Samples")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{result.task.title()} Learning Curve — {result.best_model_name}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return _save_figure(fig, output_dir, f"{result.task}_learning_curve.png")


def _plot_regression(result, output_dir):
    actual = np.asarray(result.test_targets, dtype=float).ravel()
    predicted = np.asarray(result.test_predictions, dtype=float).ravel()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.75, edgecolors="black", linewidths=0.35)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")
    ax.set_title("Actual vs Predicted")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    actual_path = _save_figure(fig, output_dir, "regression_actual_vs_predicted.png")

    residuals = actual - predicted
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(predicted, residuals, alpha=0.75, edgecolors="black", linewidths=0.35)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals (Actual - Predicted)")
    ax.set_title("Residual Plot")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    residual_path = _save_figure(fig, output_dir, "regression_residuals.png")
    return [actual_path, residual_path]


def _plot_classification(result, output_dir):
    actual = np.asarray(result.test_targets).ravel()
    predicted = np.asarray(result.test_predictions).ravel()
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(actual, predicted, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    paths = [_save_figure(fig, output_dir, "classification_confusion_matrix.png")]
    probabilities = result.test_probabilities
    if probabilities is not None and len(np.unique(actual)) == 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(actual, probabilities, ax=ax)
        ax.set_title("ROC Curve")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        paths.append(_save_figure(fig, output_dir, "classification_roc_curve.png"))
    return paths


def plot_selection_results(result, X_train, y_train, output_dir="outputs/plots", show=True):
    output_dir = Path(output_dir)
    paths = [_plot_leaderboard(result, output_dir)]
    if result.task == "regression":
        paths.extend(_plot_regression(result, output_dir))
    else:
        paths.extend(_plot_classification(result, output_dir))
    paths.append(_plot_learning_curve(result, X_train, y_train, output_dir))
    if show:
        plt.show()
    else:
        plt.close("all")
    return paths


def plot_cv_comparison(comparison, metric="Mean Error"):
    """Plot a compare_cv_methods/compare_fold_counts result DataFrame."""
    if metric not in comparison.columns:
        metric = "Mean Score"
    label = "Method" if "Method" in comparison.columns else "Folds"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comparison[label].astype(str), comparison[metric])
    ax.set_xlabel(label)
    ax.set_ylabel(metric)
    ax.set_title("Cross-Validation Comparison")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig, ax
