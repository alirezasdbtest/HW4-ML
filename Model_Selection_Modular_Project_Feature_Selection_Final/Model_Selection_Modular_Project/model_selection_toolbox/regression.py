import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .preprocessing import NormalizationToolbox
from .validation import InputValidator


class GradientDescentToolbox(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        learning_rate=0.01,
        n_iterations=2000,
        tolerance=1e-8,
        patience=20,
        normalize=True
    ):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.tolerance = tolerance
        self.patience = patience
        self.normalize = normalize

    def fit(self, X, y):
        X, y = InputValidator.validate_features(X), InputValidator.validate_regression_target(y)
        if len(X) != len(y):
            raise ValueError("X and y have different sample counts.")
        if self.learning_rate <= 0 or self.n_iterations <= 0 or self.patience <= 0 or self.tolerance < 0:
            raise ValueError("Invalid optimization parameters.")
        self.n_features_in_ = X.shape[1]
        self.scaler_ = NormalizationToolbox("standard") if self.normalize else None
        X_work = self.scaler_.fit_transform(X) if self.scaler_ else X
        self.weights_ = np.zeros(X_work.shape[1], dtype=float)
        self.bias_ = 0.0
        self.cost_history_ = []
        self.converged_ = False
        stable_iterations = 0
        previous_cost = np.inf
        m = len(y)
        for iteration in range(self.n_iterations):
            errors = X_work @ self.weights_ + self.bias_ - y
            self.weights_ -= self.learning_rate * (X_work.T @ errors) / m
            self.bias_ -= self.learning_rate * np.sum(errors) / m
            current_errors = X_work @ self.weights_ + self.bias_ - y
            cost = float(np.sum(current_errors ** 2) / (2 * m))
            self.cost_history_.append(cost)
            if abs(previous_cost - cost) <= self.tolerance:
                stable_iterations += 1
            else:
                stable_iterations = 0
            if stable_iterations >= self.patience:
                self.converged_ = True
                break
            previous_cost = cost
        self.n_iter_ = len(self.cost_history_)
        self.fitted_ = True
        return self

    def predict(self, X):
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit() before predict().")
        X = InputValidator.validate_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match fitted data.")
        X_work = self.scaler_.transform(X) if self.scaler_ else X
        return X_work @ self.weights_ + self.bias_


class ClosedFormToolbox(BaseEstimator, RegressorMixin):
    def __init__(self, normalize=False):
        self.normalize = normalize

    def fit(self, X, y):
        X, y = InputValidator.validate_features(X), InputValidator.validate_regression_target(y)
        if len(X) != len(y):
            raise ValueError("X and y have different sample counts.")
        self.n_features_in_ = X.shape[1]
        self.scaler_ = NormalizationToolbox("standard") if self.normalize else None
        X_work = self.scaler_.fit_transform(X) if self.scaler_ else X
        design = np.c_[np.ones(X_work.shape[0]), X_work]
        theta = np.linalg.pinv(design) @ y
        self.bias_ = float(theta[0])
        self.weights_ = theta[1:]
        self.fitted_ = True
        return self

    def predict(self, X):
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit() before predict().")
        X = InputValidator.validate_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match fitted data.")
        X_work = self.scaler_.transform(X) if self.scaler_ else X
        return X_work @ self.weights_ + self.bias_


class HoughTransformToolbox:
    def __init__(self, theta_resolution=180, rho_resolution=200):
        if theta_resolution < 2 or rho_resolution < 2:
            raise ValueError("Resolutions must be at least 2.")
        self.theta_resolution = theta_resolution
        self.rho_resolution = rho_resolution

    def fit(self, X, y):
        X = InputValidator.validate_features(X)
        y = InputValidator.validate_regression_target(y, len(X))
        if X.shape[1] != 1:
            raise ValueError("Hough Transform requires exactly one feature.")
        x_values = X[:, 0]
        self.thetas_ = np.linspace(-np.pi / 2, np.pi / 2, self.theta_resolution, endpoint=False)
        max_rho = np.sqrt(max(np.max(x_values) ** 2, np.max(y) ** 2))
        self.rhos_ = np.linspace(-max_rho, max_rho, self.rho_resolution)
        self.accumulator_ = np.zeros((self.rho_resolution, self.theta_resolution), dtype=int)
        for x_value, y_value in zip(x_values, y):
            rho_values = x_value * np.cos(self.thetas_) + y_value * np.sin(self.thetas_)
            rho_indices = np.abs(self.rhos_[:, None] - rho_values[None, :]).argmin(axis=0)
            np.add.at(self.accumulator_, (rho_indices, np.arange(self.theta_resolution)), 1)
        peak = np.unravel_index(np.argmax(self.accumulator_), self.accumulator_.shape)
        rho = self.rhos_[peak[0]]
        theta = self.thetas_[peak[1]]
        if abs(np.sin(theta)) < 1e-8:
            raise ValueError("Detected line is approximately vertical.")
        self.detected_line_ = {
            "rho": float(rho),
            "theta": float(theta),
            "slope": float(-np.cos(theta) / np.sin(theta)),
            "intercept": float(rho / np.sin(theta))
        }
        return self
