import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .preprocessing import NormalizationToolbox
from .validation import InputValidator


class LogisticRegressionScratch(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        learning_rate=0.1,
        epochs=1500,
        lambda_reg=0.0,
        regularization=None,
        normalize=True,
        threshold=0.5
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.lambda_reg = lambda_reg
        self.regularization = regularization
        self.normalize = normalize
        self.threshold = threshold

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _loss(self, y, probabilities):
        eps = 1e-12
        probabilities = np.clip(probabilities, eps, 1 - eps)
        loss = -np.mean(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities))
        if self.regularization == "l1":
            loss += self.lambda_reg * np.sum(np.abs(self.weights_)) / len(y)
        elif self.regularization == "l2":
            loss += self.lambda_reg * np.sum(self.weights_ ** 2) / (2 * len(y))
        return float(loss)

    def fit(self, X, y):
        X = InputValidator.validate_features(X)
        y = InputValidator.validate_classification_target(y, len(X))
        if self.learning_rate <= 0 or self.epochs <= 0 or self.lambda_reg < 0:
            raise ValueError("Invalid optimization parameters.")
        if self.regularization not in (None, "l1", "l2"):
            raise ValueError("regularization must be None, 'l1', or 'l2'.")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between zero and one.")
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.array([0, 1])):
            self.class_to_binary_ = {self.classes_[0]: 0, self.classes_[1]: 1}
            y_binary = np.array([self.class_to_binary_[v] for v in y], dtype=float)
        else:
            y_binary = y.astype(float)
        self.n_features_in_ = X.shape[1]
        self.scaler_ = NormalizationToolbox("standard") if self.normalize else None
        X_work = self.scaler_.fit_transform(X) if self.scaler_ else X
        self.weights_ = np.zeros(X_work.shape[1], dtype=float)
        self.bias_ = 0.0
        self.loss_history_ = []
        m = len(y_binary)
        for _ in range(self.epochs):
            probabilities = self._sigmoid(X_work @ self.weights_ + self.bias_)
            errors = probabilities - y_binary
            dw = X_work.T @ errors / m
            db = np.sum(errors) / m
            if self.regularization == "l1":
                dw += self.lambda_reg * np.sign(self.weights_) / m
            elif self.regularization == "l2":
                dw += self.lambda_reg * self.weights_ / m
            self.weights_ -= self.learning_rate * dw
            self.bias_ -= self.learning_rate * db
            updated = self._sigmoid(X_work @ self.weights_ + self.bias_)
            self.loss_history_.append(self._loss(y_binary, updated))
        self.fitted_ = True
        return self

    def predict_proba(self, X):
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit() before predict_proba().")
        X = InputValidator.validate_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match fitted data.")
        X_work = self.scaler_.transform(X) if self.scaler_ else X
        positive = self._sigmoid(X_work @ self.weights_ + self.bias_)
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        positive = self.predict_proba(X)[:, 1]
        binary = (positive >= self.threshold).astype(int)
        if np.array_equal(self.classes_, np.array([0, 1])):
            return binary
        return np.asarray([self.classes_[i] for i in binary])
