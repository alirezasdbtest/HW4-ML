# Modular Model Selection Toolbox

A reusable Python project for comparing, tuning, and selecting machine-learning models for **Regression** and **Binary Classification**.

The project brings together the algorithms developed in the earlier Linear Regression Toolbox and Logistic Regression notebook. The algorithms are exposed through a common estimator interface, registered in one place, and evaluated by a shared model-selection engine.

## Main capabilities

- Modular architecture with separate regression, classification, preprocessing, metrics, diagnostics, and model-selection modules.
- Reuse of the NumPy Batch Gradient Descent and Pseudo-Inverse Closed-Form regression implementations.
- Reuse of the NumPy Logistic Regression implementation with no regularization, L1 regularization, and L2 regularization.
- A registry that allows new algorithms to be added without changing the model-selection engine.
- Separate evaluation rules for regression and classification.
- K-Fold and Stratified K-Fold Cross-Validation.
- Random Subsampling, Leave-One-Out (LOOCV), and Repeated K-Fold / Repeated Stratified K-Fold.
- Side-by-side comparison of CV strategies and fold counts (including 3, 5, and 10 folds).
- Hyperparameter search using candidate parameter grids.
- An untouched independent Test Set for final evaluation.
- Regression metrics: MAE, MSE, RMSE, and R².
- Classification metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, and ROC-AUC when probabilities are available.
- Learning Curve analysis, scale-aware Bias/Variance diagnosis, and suggested next experiments for likely underfitting/overfitting.
- CSV loading helper for numeric datasets.
- Automated tests.

## Project structure

```text
Model_Selection_Modular_Project/
├── model_selection_toolbox/
│   ├── __init__.py
│   ├── validation.py
│   ├── preprocessing.py
│   ├── regression.py
│   ├── classification.py
│   ├── registry.py
│   ├── metrics.py
│   ├── search.py
│   ├── cross_validation.py
│   ├── diagnostics.py
│   ├── plots.py
│   └── data.py
├── examples/
│   ├── __init__.py
│   └── run_demo.py
├── tests/
│   └── test_toolbox.py
├── main.py
├── requirements.txt
└── pyproject.toml
```

## Installation

Python 3.9 or newer is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks environment activation, run the commands below in Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### Google Colab

Upload and extract the project ZIP, then run:

```python
%cd /content/Model_Selection_Modular_Project
!pip install -r requirements.txt
!pip install -e .
```

## Run the complete demonstration

From the project root:

```bash
python main.py
```

Or:

```bash
python -m examples.run_demo
```

The demonstration runs one regression experiment and one binary-classification experiment. Each experiment prints a cross-validation leaderboard, the selected model and parameters, and final independent Test Set metrics.

## How model selection works

1. The dataset is divided into a development set and an independent Test Set.
2. Candidate models and parameter combinations are evaluated only on the development set.
3. The default strategy is shuffled K-Fold for regression and Stratified K-Fold for classification.
4. The selector can also use Random Subsampling, LOOCV, or Repeated K-Fold (Repeated Stratified K-Fold for classification).
5. The best candidate is selected using the mean Cross-Validation score.
6. The selected estimator is fitted again on the complete development set.
7. The independent Test Set is evaluated once after selection.

The default regression objective is minimum MSE, implemented through scikit-learn's `neg_mean_squared_error` scoring convention. The default classification objective is maximum F1 score. A custom scikit-learn scoring name can be passed to `ModelSelector`. The classification default uses F1 with the larger sorted class label as the positive class.

The Test Set is not used to select the algorithm or tune its parameters.

## Use your own dataset

The model-selection engine accepts numeric feature matrices and target arrays.

```python
import pandas as pd

from model_selection_toolbox.registry import create_default_registry
from model_selection_toolbox.search import ModelSelector

data = pd.read_csv("your_dataset.csv")
target_column = "target"

X = data.drop(columns=[target_column]).to_numpy()
y = data[target_column].to_numpy()

registry = create_default_registry()
selector = ModelSelector(
    registry=registry,
    cv=5,
    test_size=0.2,
    random_state=42
)

result = selector.select(X, y, task="regression")

print(result.leaderboard)
print(result.best_model_name)
print(result.best_parameters)
print(result.test_metrics)
```

For binary classification, set `task="classification"`. The target must contain exactly two classes for the included scratch Logistic Regression implementation. The scikit-learn logistic regression candidate also supports binary classification in this project.

Categorical feature encoding is provided by `EncodingToolbox`. Fit it on the training data and apply the same fitted encoder to validation and test data. For production workflows, preprocessing should be placed inside a scikit-learn Pipeline so each cross-validation fold learns preprocessing parameters only from its own training fold.

## Add a new algorithm

New models must follow the scikit-learn estimator interface:

- `fit(X, y)` trains the estimator and returns `self`.
- `predict(X)` returns predictions.
- Classification estimators should expose `classes_`.
- Classification estimators may implement `predict_proba(X)` to enable ROC-AUC evaluation.
- Constructor parameters must be explicit so scikit-learn can clone the estimator during Cross-Validation.

Register a new regression model:

```python
from model_selection_toolbox.registry import create_default_registry
from sklearn.linear_model import Lasso

registry = create_default_registry()

registry.register(
    name="lasso_regression",
    task="regression",
    factory=lambda: Lasso(max_iter=10000),
    param_grid={
        "alpha": [0.001, 0.01, 0.1, 1.0]
    },
    description="L1-regularized linear regression"
)
```

Register a new classification model:

```python
from sklearn.ensemble import RandomForestClassifier
from model_selection_toolbox.registry import create_default_registry

registry = create_default_registry()

registry.register(
    name="random_forest",
    task="classification",
    factory=lambda: RandomForestClassifier(random_state=42),
    param_grid={
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10]
    },
    description="Random Forest classifier"
)
```

Then run the selector:

```python
result = selector.select(X, y, task="regression")
```

The engine automatically includes all registered candidates for the requested task. To run only selected candidates:

```python
result = selector.select(
    X,
    y,
    task="regression",
    model_names=["closed_form", "gradient_descent", "lasso_regression"]
)
```

## Included algorithms

### Regression

| Model | Origin | Purpose |
|---|---|---|
| `gradient_descent` | Previous Linear Regression Toolbox | NumPy Batch Gradient Descent |
| `closed_form` | Previous Linear Regression Toolbox | Pseudo-Inverse analytical solution |
| `polynomial_ridge` | Scikit-learn components | Polynomial features with Ridge regularization |

The previous Hough Transform implementation is retained as `HoughTransformToolbox`. It is a geometric feature/line-detection utility, not a general-purpose regressor, so it is intentionally not included as a direct candidate in the regression leaderboard.

### Classification

| Model | Origin | Purpose |
|---|---|---|
| `logistic_scratch` | Previous Logistic Regression notebook | NumPy Logistic Regression with optional L1/L2 |
| `logistic_sklearn` | Scikit-learn | Reference Logistic Regression implementation |

## Diagnostics

Learning Curve example:

```python
from model_selection_toolbox.diagnostics import plot_learning_curve

fig, ax = plot_learning_curve(
    estimator=result.best_estimator,
    X=X,
    y=y,
    task="regression",
    cv=5
)
```

Bias/Variance helper:

```python
from model_selection_toolbox.diagnostics import diagnose_bias_variance

message = diagnose_bias_variance(
    training_score=12.5,
    validation_score=15.2,
    task="regression",
    tolerance=0.1
)

print(message)
```

For regression, the helper expects error values such as MSE. For classification, it expects score values such as Accuracy or F1. The helper is an educational heuristic; use the full learning curve and cross-validation results for a more reliable diagnosis.

## Run tests

From the project root:

```bash
pytest -q
```

## Important methodological notes

- Regression and classification are separate tasks and must not be ranked with one shared metric.
- The default scoring functions are `neg_mean_squared_error` for regression and `f1` for binary classification.
- Cross-validation is performed only on the development portion of the data.
- The final Test Set is kept outside model and hyperparameter selection.
- Scaling inside the included scratch estimators is fitted separately during each Cross-Validation training fold.
- `EncodingToolbox` is provided as a reusable preprocessing utility. For cross-validation with categorical data, integrate encoding into a fold-aware pipeline to avoid information leakage.
- The included Logistic Regression implementation is binary. Multiclass classification requires a One-vs-Rest or multinomial extension.
- Model selection quality depends on representative data, appropriate metrics, sensible parameter grids, and sufficient sample size.

## Compatibility and extension

The registry uses factories to create fresh estimators. This is important because every Cross-Validation fold must start with a new, unfitted model. Avoid registering a pre-fitted estimator instance.

The project is designed to be extended incrementally. A new estimator can be placed in the relevant module, registered in `registry.py` or in user code, and evaluated by the same selection engine without rewriting the Cross-Validation logic.

## Visualization and Diagnostics

Running `python main.py` now generates and displays model-selection plots for both tasks. The images are also saved automatically under `outputs/plots/`.

Regression plots:
- Cross-validation leaderboard with score variability
- Actual vs. predicted values
- Residuals vs. predicted values
- Learning curve

Classification plots:
- Cross-validation leaderboard with score variability
- Confusion matrix
- ROC curve when probability estimates are available
- Learning curve

The learning curves are calculated using only the training portion of the data. The independent test set remains reserved for final evaluation.


## Cross-validation strategies

```python
from model_selection_toolbox.cross_validation import (
    compare_cv_methods, compare_fold_counts
)
from sklearn.linear_model import LinearRegression

# Compare Random Subsampling, K-Fold, LOOCV and Repeated 10-Fold
method_results = compare_cv_methods(LinearRegression(), X, y, task="regression")
print(method_results)

# Compare the effect of choosing 3, 5 or 10 folds
fold_results = compare_fold_counts(LinearRegression(), X, y, fold_counts=(3, 5, 10))
print(fold_results)
```

The same strategies can be used directly by `ModelSelector`:

```python
selector = ModelSelector(
    registry, cv=5, cv_strategy="repeated_kfold", n_repeats=10
)
result = selector.select(X, y, task="regression")
```

Supported `cv_strategy` values are `kfold`, `random_subsampling`, `loo`, and `repeated_kfold`. LOOCV can be slow on large datasets; use it for small datasets or focused experiments. The comparison helper allows explicit method configurations to control runtime.

## Problem diagnosis

```python
from model_selection_toolbox.diagnostics import (
    diagnose_bias_variance, suggest_diagnostic_actions
)

message = diagnose_bias_variance(
    training_score=1.2, validation_score=4.8,
    task="regression", target_scale=float(y.std())
)
print(message)
for suggestion in suggest_diagnostic_actions(message):
    print("-", suggestion)
```

For regression, pass training and validation **errors** and preferably `target_scale` (for MSE, use the variance of the training targets). For classification, pass training and validation **scores** between 0 and 1. These diagnostics are heuristics, not statistical proofs; interpret them together with the learning curve, baseline performance, and domain context.

The default polynomial Ridge grid in `registry.py` varies polynomial degree and Ridge `alpha` (regularization strength), so the leaderboard provides practical model-complexity and regularization comparisons. The recommended diagnostic actions mirror the lecture: more data, fewer/more features, simpler/more complex models, and lower/higher regularization.


## Feature Selection module

The project now includes a complete Feature Selection component, alongside the
existing Model Selection toolbox.

### Contents

- Course concepts: Feature Selection vs. Feature Extraction, reasons for
  selection, the two-stage process (Subset Generation and Subset Evaluation),
  and stopping criteria.
- Filter criteria: Pearson correlation, interclass distance, Mutual
  Information, Information Gain, and the course relevance/redundancy subset
  criterion.
- Search strategies: exhaustive search, Best Individual N, SFS, SBS,
  Plus-L Minus-R, Bidirectional Search, Sequential Floating Forward Selection,
  Simulated Annealing, Genetic Algorithms, and Beam Search.
- Wrapper evaluation using cross-validation and a reusable objective function.
- A complete explanatory notebook at
  `notebooks/Feature_Selection.ipynb`.
- An executable compact example at `examples/feature_selection_demo.py`.

### Run the Feature Selection example

```bash
python -m examples.feature_selection_demo
```

### Use the Feature Selection module

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from model_selection_toolbox.feature_selection import (
    pearson_feature_scores, mutual_information_scores,
    WrapperObjective, sfs
)

data = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2,
    stratify=data.target, random_state=42
)

print(pearson_feature_scores(X_train, y_train).head(10))
print(mutual_information_scores(X_train, y_train).head(10))

estimator = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=5000)
)
objective = WrapperObjective(estimator=estimator, cv=5).fit_data(
    X_train, y_train
)
selected_indices = sfs(objective, X_train.shape[1], 10)
selected_columns = X_train.columns[sorted(selected_indices)].tolist()
print(selected_columns)
```

### Methodological notes

- Filter scores are calculated from the training data; the independent test
  set must remain untouched until final evaluation.
- `WrapperObjective` uses stratified cross-validation for classification and
  ordinary K-Fold for regression.
- `course_subset_criterion` implements the course's relevance/redundancy
  expression. For a one-feature subset, where the slide expression's
  redundancy denominator is zero, it returns the relevance score.
- Mutual Information is estimated by quantile binning for numeric features.
  Information Gain is implemented as the best single-threshold entropy
  reduction for each numeric feature. These are practical estimators, and
  their discretization/threshold choices should be reported.
- Search strategies return sets of integer feature indices. Their objective
  must return a score where larger values are better.
- Sequential Floating Selection, Plus-L Minus-R, randomized search, and
  Beam Search are educational implementations. Their settings (such as
  L/R, beam width, population size, and iteration count) affect results.
- The full notebook contains additional experiments and explanations; the
  Python module exposes reusable functions for modular project code.
