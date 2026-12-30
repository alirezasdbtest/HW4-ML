from dataclasses import dataclass, field
from typing import Callable, Dict, Any


@dataclass
class ModelDefinition:
    name: str
    task: str
    factory: Callable
    param_grid: Dict[str, list] = field(default_factory=dict)
    description: str = ""


class ModelRegistry:
    def __init__(self):
        self._models = {"regression": {}, "classification": {}}

    def register(self, name, task, factory, param_grid=None, description=""):
        if task not in self._models:
            raise ValueError("task must be 'regression' or 'classification'.")
        if not name or name in self._models[task]:
            raise ValueError(f"Invalid or duplicate model name: {name}")
        self._models[task][name] = ModelDefinition(
            name=name,
            task=task,
            factory=factory,
            param_grid=param_grid or {},
            description=description
        )
        return self

    def get(self, task, name):
        try:
            return self._models[task][name]
        except KeyError as exc:
            raise KeyError(f"Model '{name}' is not registered for task '{task}'.") from exc

    def list_models(self, task=None):
        if task is None:
            return {key: list(value) for key, value in self._models.items()}
        if task not in self._models:
            raise ValueError("Unknown task.")
        return list(self._models[task])

    def definitions(self, task):
        if task not in self._models:
            raise ValueError("Unknown task.")
        return list(self._models[task].values())


def create_default_registry():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from .classification import LogisticRegressionScratch
    from .regression import ClosedFormToolbox, GradientDescentToolbox

    registry = ModelRegistry()
    registry.register(
        "gradient_descent",
        "regression",
        lambda: GradientDescentToolbox(),
        {
            "learning_rate": [0.005, 0.01, 0.03],
            "n_iterations": [1500, 3000],
            "normalize": [True]
        },
        "Previous NumPy batch gradient descent implementation"
    )
    registry.register(
        "closed_form",
        "regression",
        lambda: ClosedFormToolbox(),
        {"normalize": [False, True]},
        "Previous NumPy pseudo-inverse closed-form implementation"
    )
    registry.register(
        "polynomial_ridge",
        "regression",
        lambda: Pipeline([
            ("polynomial", PolynomialFeatures(include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge())
        ]),
        {
            "polynomial__degree": [1, 2, 3, 4, 5],
            "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        },
        "Polynomial feature expansion with standardized Ridge regression"
    )
    registry.register(
        "logistic_scratch",
        "classification",
        lambda: LogisticRegressionScratch(),
        {
            "learning_rate": [0.03, 0.1],
            "epochs": [1000, 2000],
            "regularization": [None, "l1", "l2"],
            "lambda_reg": [0.0, 0.1, 1.0],
            "normalize": [True]
        },
        "Previous NumPy logistic regression implementation with L1 and L2"
    )
    registry.register(
        "logistic_sklearn",
        "classification",
        lambda: LogisticRegression(max_iter=3000, solver="liblinear"),
        {
            "C": [0.01, 0.1, 1.0, 10.0]
        },
        "Scikit-learn L2 Logistic Regression reference implementation"
    )
    return registry
