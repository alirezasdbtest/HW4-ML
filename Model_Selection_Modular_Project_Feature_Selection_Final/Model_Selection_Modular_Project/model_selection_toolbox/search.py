from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import f1_score, make_scorer
from .cross_validation import make_cv_splitter

from .metrics import classification_metrics, regression_metrics
from .validation import InputValidator


@dataclass
class SelectionResult:
    task: str
    leaderboard: pd.DataFrame
    best_model_name: str
    best_parameters: dict
    best_estimator: object
    validation_score: float
    test_metrics: dict
    test_predictions: np.ndarray
    test_targets: np.ndarray
    test_probabilities: object
    training_features: np.ndarray
    training_targets: np.ndarray


class ModelSelector:
    def __init__(self, registry, cv=5, test_size=0.2, random_state=42, scoring=None, n_jobs=None, cv_strategy="kfold", n_repeats=10):
        if cv < 2:
            raise ValueError("cv must be at least 2.")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between zero and one.")
        self.registry = registry
        self.cv = cv
        self.test_size = test_size
        self.random_state = random_state
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.cv_strategy = cv_strategy
        self.n_repeats = n_repeats

    @staticmethod
    def _parameter_combinations(param_grid):
        if not param_grid:
            return [{}]
        keys = list(param_grid)
        return [dict(zip(keys, values)) for values in product(*(param_grid[key] for key in keys))]

    def _splitter(self, task):
        return make_cv_splitter(
            method=self.cv_strategy, task=task, n_splits=self.cv,
            n_repeats=self.n_repeats, random_state=self.random_state
        )

    def _default_scoring(self, task, y):
        if self.scoring:
            return self.scoring
        if task == "regression":
            return "neg_mean_squared_error"
        return make_scorer(f1_score, pos_label=np.unique(y)[1], zero_division=0)

    def _fit_task(self, task, X, y):
        stratify = y if task == "classification" else None
        return train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify
        )

    def select(self, X, y, task, model_names=None):
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'.")
        X = InputValidator.validate_features(X)
        y = (InputValidator.validate_regression_target(y, len(X)) if task == "regression"
             else InputValidator.validate_classification_target(y, len(X)))
        if task == "classification" and np.min(np.unique(y, return_counts=True)[1]) < self.cv:
            raise ValueError("Each class must have at least cv samples for stratified K-fold.")
        X_train, X_test, y_train, y_test = self._fit_task(task, X, y)
        definitions = self.registry.definitions(task)
        if model_names is not None:
            selected = set(model_names)
            definitions = [item for item in definitions if item.name in selected]
            missing = selected - {item.name for item in definitions}
            if missing:
                raise KeyError(f"Unknown model names for {task}: {sorted(missing)}")
        if not definitions:
            raise ValueError(f"No models registered for {task}.")
        splitter = self._splitter(task)
        scoring = self._default_scoring(task, y_train)
        rows = []
        best = None
        for definition in definitions:
            for parameters in self._parameter_combinations(definition.param_grid):
                estimator = definition.factory()
                if parameters:
                    estimator.set_params(**parameters)
                scores = cross_val_score(
                    estimator,
                    X_train,
                    y_train,
                    cv=splitter,
                    scoring=scoring,
                    n_jobs=self.n_jobs,
                    error_score="raise"
                )
                mean_score = float(np.mean(scores))
                std_score = float(np.std(scores))
                row = {
                    "Model": definition.name,
                    "Parameters": parameters,
                    "CV Mean Score": mean_score,
                    "CV Std": std_score,
                    "Scoring": scoring
                }
                rows.append(row)
                if best is None or mean_score > best["score"]:
                    best = {
                        "name": definition.name,
                        "parameters": parameters,
                        "score": mean_score,
                        "factory": definition.factory
                    }
        leaderboard = pd.DataFrame(rows).sort_values("CV Mean Score", ascending=False).reset_index(drop=True)
        best_estimator = best["factory"]()
        if best["parameters"]:
            best_estimator.set_params(**best["parameters"])
        start = perf_counter()
        best_estimator.fit(X_train, y_train)
        training_time = perf_counter() - start
        predictions = best_estimator.predict(X_test)
        probabilities = None
        if task == "regression":
            test_metrics = regression_metrics(y_test, predictions)
        else:
            if hasattr(best_estimator, "predict_proba"):
                probabilities = best_estimator.predict_proba(X_test)[:, 1]
            test_metrics = classification_metrics(y_test, predictions, probabilities)
        test_metrics["Training Time (s)"] = float(training_time)
        test_metrics["Test Samples"] = int(len(y_test))
        return SelectionResult(
            task=task,
            leaderboard=leaderboard,
            best_model_name=best["name"],
            best_parameters=best["parameters"],
            best_estimator=best_estimator,
            validation_score=best["score"],
            test_metrics=test_metrics,
            test_predictions=np.asarray(predictions),
            test_targets=np.asarray(y_test),
            test_probabilities=None if probabilities is None else np.asarray(probabilities),
            training_features=np.asarray(X_train),
            training_targets=np.asarray(y_train)
        )
