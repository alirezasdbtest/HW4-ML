from model_selection_toolbox.data import make_classification_demo, make_regression_demo
from model_selection_toolbox.registry import create_default_registry
from model_selection_toolbox.search import ModelSelector
from model_selection_toolbox.plots import plot_selection_results, plot_cv_comparison
from model_selection_toolbox.cross_validation import compare_cv_methods, compare_fold_counts
from model_selection_toolbox.diagnostics import diagnose_bias_variance, suggest_diagnostic_actions
from sklearn.linear_model import LinearRegression


def run_regression():
    X, y = make_regression_demo()
    registry = create_default_registry()
    selector = ModelSelector(registry, cv=5, test_size=0.2, random_state=42)
    result = selector.select(X, y, task="regression")
    print("\nREGRESSION LEADERBOARD")
    print(result.leaderboard.head(10).to_string(index=False))
    print("\nSELECTED MODEL")
    print(result.best_model_name)
    print(result.best_parameters)
    print("\nINDEPENDENT TEST RESULTS")
    print(result.test_metrics)
    paths = plot_selection_results(result, result.training_features, result.training_targets)
    print("\nGENERATED PLOTS")
    for path in paths:
        print(path)


def run_cv_diagnostics():
    X, y = make_regression_demo()
    estimator = LinearRegression()
    methods = compare_cv_methods(estimator, X, y, task="regression")
    folds = compare_fold_counts(estimator, X, y, task="regression")
    print("\nCROSS-VALIDATION METHODS")
    print(methods.to_string(index=False))
    print("\nFOLD-COUNT COMPARISON")
    print(folds.to_string(index=False))
    from pathlib import Path
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)
    fig, _ = plot_cv_comparison(methods)
    fig.savefig("outputs/plots/cv_method_comparison.png", dpi=160, bbox_inches="tight")
    diagnosis = diagnose_bias_variance(1.0, 2.0, task="regression", target_scale=float(y.var()))
    print("\nBIAS / VARIANCE DIAGNOSIS")
    print(diagnosis)
    print("\nSUGGESTED NEXT EXPERIMENTS")
    for action in suggest_diagnostic_actions(diagnosis):
        print("-", action)


def run_classification():
    X, y = make_classification_demo()
    registry = create_default_registry()
    selector = ModelSelector(registry, cv=5, test_size=0.2, random_state=42)
    result = selector.select(X, y, task="classification")
    print("\nCLASSIFICATION LEADERBOARD")
    print(result.leaderboard.head(10).to_string(index=False))
    print("\nSELECTED MODEL")
    print(result.best_model_name)
    print(result.best_parameters)
    print("\nINDEPENDENT TEST RESULTS")
    print(result.test_metrics)
    paths = plot_selection_results(result, result.training_features, result.training_targets)
    print("\nGENERATED PLOTS")
    for path in paths:
        print(path)


if __name__ == "__main__":
    run_regression()
    run_classification()
    run_cv_diagnostics()
