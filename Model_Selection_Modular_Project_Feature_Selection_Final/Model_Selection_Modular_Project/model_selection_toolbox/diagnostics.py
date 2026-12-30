"""Learning-curve and practical bias/variance diagnostics."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve


def plot_learning_curve(estimator, X, y, task="regression", cv=5, scoring=None, random_state=42):
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'.")
    if scoring is None:
        scoring = "neg_mean_squared_error" if task == "regression" else "f1"
    train_sizes, train_scores, validation_scores = learning_curve(
        estimator, X, y, cv=cv, scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 8), shuffle=True,
        random_state=random_state, n_jobs=None
    )
    if task == "regression":
        train_mean = np.sqrt(np.maximum(0, -train_scores.mean(axis=1)))
        validation_mean = np.sqrt(np.maximum(0, -validation_scores.mean(axis=1)))
        ylabel = "RMSE"
    else:
        train_mean = train_scores.mean(axis=1)
        validation_mean = validation_scores.mean(axis=1)
        ylabel = scoring
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, marker="o", label="Training")
    ax.plot(train_sizes, validation_mean, marker="o", label="Cross-validation")
    ax.set_xlabel("Number of Training Samples")
    ax.set_ylabel(ylabel)
    ax.set_title("Learning Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def diagnose_bias_variance(training_score, validation_score, task="regression",
                           tolerance=0.1, target_scale=None):
    """Interpret scores. For regression scores are MSE-like errors and target_scale is the target variance; for classification they are scores."""
    if task == "regression":
        if training_score < 0 or validation_score < 0:
            raise ValueError("Regression errors must be non-negative.")
        scale = float(target_scale) if target_scale is not None else 1.0
        if scale <= 0:
            raise ValueError("target_scale must be positive.")
        gap = (validation_score - training_score) / scale
        train_level = training_score / scale
        val_level = validation_score / scale
        if train_level > tolerance and val_level > tolerance:
            return "High bias is likely: both normalized training and validation errors are high."
        if train_level <= tolerance and gap > tolerance:
            return "High variance is likely: training error is low relative to target scale, but validation error is higher."
        return "No strong bias or variance warning from the supplied scores; inspect the learning curve and domain context."
    if task == "classification":
        if not (0 <= training_score <= 1 and 0 <= validation_score <= 1):
            raise ValueError("Classification scores must be between 0 and 1.")
        gap = training_score - validation_score
        if training_score < 0.7 and validation_score < 0.7:
            return "High bias may be present: both training and validation scores are low."
        if training_score >= 0.85 and gap > tolerance:
            return "High variance may be present: training score is high but validation score is lower."
        return "No strong bias or variance warning; inspect class balance, baseline and learning curve."
    raise ValueError("task must be 'regression' or 'classification'.")


def diagnose_learning_curve(training_values, validation_values, task="regression",
                            relative_gap_tolerance=0.1):
    """Diagnose the final point of a learning curve; values are errors for regression and scores for classification."""
    train = np.asarray(training_values, dtype=float)
    valid = np.asarray(validation_values, dtype=float)
    if train.ndim != 1 or valid.ndim != 1 or len(train) != len(valid) or len(train) == 0:
        raise ValueError("Training and validation curves must be non-empty 1D arrays of equal length.")
    return diagnose_bias_variance(float(train[-1]), float(valid[-1]), task,
                                  tolerance=relative_gap_tolerance)


def suggest_diagnostic_actions(diagnosis):
    """Return standard next experiments for a likely bias/variance diagnosis."""
    text = str(diagnosis).lower()
    if "no strong" in text or "cannot diagnose" in text:
        return [
            "Inspect the learning curve and compare against a simple baseline.",
            "Check data quality, class balance and the suitability of the metric.",
            "Use a held-out test set only for the final unbiased evaluation."
        ]
    if "bias" in text:
        return [
            "Try a more flexible model or higher polynomial degree.",
            "Add informative features and inspect feature quality.",
            "Decrease regularization strength (lambda) and re-evaluate with CV.",
            "Check whether the model is underfitting the training data."
        ]
    if "variance" in text:
        return [
            "Collect more training examples if possible.",
            "Try fewer features or dimensionality reduction.",
            "Try a simpler model or lower polynomial degree.",
            "Increase regularization strength (lambda) and re-evaluate with CV."
        ]
    return [
        "Inspect the learning curve and compare against a simple baseline.",
        "Check data quality, class balance and the suitability of the metric.",
        "Use a held-out test set only for the final unbiased evaluation."
    ]
