import numpy as np


class InputValidator:
    @staticmethod
    def validate_features(X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")
        if X.dtype.kind not in "iuf":
            raise TypeError("X must contain numeric, non-Boolean values.")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")
        return X.astype(float)

    @staticmethod
    def validate_regression_target(y, n_samples=None):
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1 or y.size == 0:
            raise ValueError("y must be a non-empty one-dimensional vector.")
        if y.dtype.kind not in "iuf":
            raise TypeError("Regression targets must be numeric.")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinite values.")
        if n_samples is not None and len(y) != n_samples:
            raise ValueError("X and y have different sample counts.")
        return y.astype(float)

    @staticmethod
    def validate_classification_target(y, n_samples=None):
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1 or y.size == 0:
            raise ValueError("y must be a non-empty one-dimensional vector.")
        if n_samples is not None and len(y) != n_samples:
            raise ValueError("X and y have different sample counts.")
        if len(np.unique(y)) != 2:
            raise ValueError("LogisticRegressionScratch supports binary targets only.")
        return y
