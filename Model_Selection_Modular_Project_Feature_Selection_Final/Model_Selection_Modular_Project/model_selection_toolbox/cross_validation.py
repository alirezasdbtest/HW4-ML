"""Reusable cross-validation strategies and comparison utilities."""
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold, StratifiedKFold, ShuffleSplit, StratifiedShuffleSplit,
    LeaveOneOut, RepeatedKFold, RepeatedStratifiedKFold, cross_val_score
)
from sklearn.metrics import f1_score, make_scorer


def make_cv_splitter(method="kfold", task="regression", n_splits=5,
                     test_size=0.2, n_repeats=10, random_state=42):
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'.")
    if method not in {"kfold", "random_subsampling", "loo", "repeated_kfold"}:
        raise ValueError("Unknown CV method.")
    if method == "loo":
        return LeaveOneOut()
    if method == "random_subsampling":
        cls = ShuffleSplit if task == "regression" else StratifiedShuffleSplit
        return cls(n_splits=n_splits, test_size=test_size, random_state=random_state)
    if method == "repeated_kfold":
        cls = RepeatedKFold if task == "regression" else RepeatedStratifiedKFold
        return cls(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    cls = KFold if task == "regression" else StratifiedKFold
    return cls(n_splits=n_splits, shuffle=True, random_state=random_state)


def compare_cv_methods(estimator, X, y, task="regression", scoring=None,
                       methods=None, random_state=42, n_jobs=None):
    """Compare CV estimators on the same development data; returns mean/std scores."""
    X, y = np.asarray(X), np.asarray(y).ravel()
    if len(X) != len(y) or len(y) < 3:
        raise ValueError("X and y must have matching lengths and at least 3 samples.")
    if scoring is None:
        scoring = ("neg_mean_squared_error" if task == "regression" else
                   make_scorer(f1_score, pos_label=np.unique(y)[1], zero_division=0))
    configs = methods or {
        "Random Subsampling": {"method": "random_subsampling", "n_splits": 10},
        "K-Fold": {"method": "kfold", "n_splits": 5},
        "LOOCV": {"method": "loo"},
        "Repeated K-Fold (10x10)": {"method": "repeated_kfold", "n_splits": 10, "n_repeats": 10}
    }
    rows = []
    for name, config in configs.items():
        splitter = make_cv_splitter(task=task, random_state=random_state, **config)
        if config["method"] == "loo" and len(y) > 500:
            warnings.warn("LOOCV can be computationally expensive for more than 500 samples.")
        scores = cross_val_score(estimator, X, y, cv=splitter, scoring=scoring,
                                 n_jobs=n_jobs, error_score="raise")
        rows.append({"Method": name, "Scoring": scoring,
                     "Mean Score": float(scores.mean()),
                     "Std Score": float(scores.std()), "Splits": len(scores)})
    result = pd.DataFrame(rows)
    if scoring.startswith("neg_"):
        result["Mean Error"] = -result["Mean Score"]
    return result


def compare_fold_counts(estimator, X, y, task="regression", fold_counts=(3, 5, 10),
                        scoring=None, random_state=42, n_jobs=None):
    X, y = np.asarray(X), np.asarray(y).ravel()
    if scoring is None:
        scoring = ("neg_mean_squared_error" if task == "regression" else
                   make_scorer(f1_score, pos_label=np.unique(y)[1], zero_division=0))
    rows = []
    for folds in fold_counts:
        if folds < 2 or folds > len(y):
            raise ValueError("Each fold count must be between 2 and number of samples.")
        splitter = make_cv_splitter("kfold", task, n_splits=folds, random_state=random_state)
        scores = cross_val_score(estimator, X, y, cv=splitter, scoring=scoring,
                                 n_jobs=n_jobs, error_score="raise")
        rows.append({"Folds": folds, "Mean Score": float(scores.mean()),
                     "Std Score": float(scores.std()), "Scoring": scoring})
    result = pd.DataFrame(rows)
    if scoring.startswith("neg_"):
        result["Mean Error"] = -result["Mean Score"]
    return result
