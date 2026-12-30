import numpy as np
from sklearn.datasets import make_classification, make_regression

from model_selection_toolbox.classification import LogisticRegressionScratch
from model_selection_toolbox.preprocessing import NormalizationToolbox
from model_selection_toolbox.regression import ClosedFormToolbox, GradientDescentToolbox
from model_selection_toolbox.registry import create_default_registry
from model_selection_toolbox.search import ModelSelector


def test_normalization_round_trip():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    scaler = NormalizationToolbox().fit(X)
    restored = scaler.inverse_transform(scaler.transform(X))
    assert np.allclose(restored, X)


def test_regression_estimators():
    X, y = make_regression(n_samples=120, n_features=3, noise=2, random_state=7)
    for model in (ClosedFormToolbox(), GradientDescentToolbox(n_iterations=3000)):
        model.fit(X, y)
        assert model.predict(X[:5]).shape == (5,)


def test_logistic_estimator():
    X, y = make_classification(n_samples=160, n_features=6, random_state=7)
    model = LogisticRegressionScratch(epochs=1200).fit(X, y)
    assert model.predict(X[:8]).shape == (8,)
    assert model.predict_proba(X[:8]).shape == (8, 2)


def test_model_selection_regression_and_classification():
    registry = create_default_registry()
    Xr, yr = make_regression(n_samples=100, n_features=2, noise=3, random_state=9)
    result_r = ModelSelector(registry, cv=3).select(Xr, yr, "regression", model_names=["closed_form"])
    assert result_r.best_model_name == "closed_form"
    assert "RMSE" in result_r.test_metrics
    Xc, yc = make_classification(n_samples=120, n_features=6, random_state=9)
    result_c = ModelSelector(registry, cv=3).select(Xc, yc, "classification", model_names=["logistic_scratch"])
    assert result_c.best_model_name == "logistic_scratch"
    assert "F1" in result_c.test_metrics


def test_cross_validation_strategies_and_fold_comparison():
    from sklearn.linear_model import LinearRegression
    from model_selection_toolbox.cross_validation import (
        make_cv_splitter, compare_cv_methods, compare_fold_counts
    )
    X, y = make_regression(n_samples=40, n_features=2, noise=1, random_state=12)
    assert len(list(make_cv_splitter("loo", "regression").split(X, y))) == 40
    assert len(list(make_cv_splitter("repeated_kfold", "regression", n_splits=4, n_repeats=3).split(X, y))) == 12
    methods = {
        "Random": {"method": "random_subsampling", "n_splits": 3},
        "KFold": {"method": "kfold", "n_splits": 4},
        "LOO": {"method": "loo"},
        "Repeated": {"method": "repeated_kfold", "n_splits": 4, "n_repeats": 2}
    }
    result = compare_cv_methods(LinearRegression(), X, y, methods=methods)
    assert set(result["Method"]) == set(methods)
    folds = compare_fold_counts(LinearRegression(), X, y, fold_counts=(3, 5))
    assert folds["Folds"].tolist() == [3, 5]


def test_bias_variance_diagnostic_uses_relative_scale():
    from model_selection_toolbox.diagnostics import diagnose_bias_variance
    low = diagnose_bias_variance(0.01, 0.02, "regression", target_scale=10)
    high_gap = diagnose_bias_variance(0.1, 4.0, "regression", target_scale=10)
    assert "No strong" in low
    assert "High variance" in high_gap


def test_model_selector_random_subsampling_and_input_validation():
    from model_selection_toolbox.search import ModelSelector
    from model_selection_toolbox.registry import create_default_registry
    X, y = make_regression(n_samples=80, n_features=2, noise=2, random_state=3)
    result = ModelSelector(create_default_registry(), cv=4,
                           cv_strategy="random_subsampling").select(
                               X, y, "regression", model_names=["closed_form"])
    assert result.best_model_name == "closed_form"
    try:
        ModelSelector(create_default_registry()).select([[1, float("nan")]], [1], "regression")
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite features should be rejected.")


def test_feature_selection_filter_scores_and_search_strategies():
    from model_selection_toolbox.feature_selection import (
        pearson_feature_scores, interclass_distance_scores,
        mutual_information_scores, information_gain_scores,
        best_individual, exhaustive, sfs, sbs, plus_l_minus_r,
        bidirectional, sffs, simulated_annealing, genetic_algorithm, beam_search
    )
    rng = np.random.default_rng(21)
    X = rng.normal(size=(100, 5))
    y = (X[:, 0] + 0.4 * X[:, 1] > 0).astype(int)
    assert len(pearson_feature_scores(X, y)) == 5
    assert len(interclass_distance_scores(X, y)) == 5
    assert len(mutual_information_scores(X, y)) == 5
    assert len(information_gain_scores(X, y)) == 5

    objective = lambda subset: float(sum((i + 1) for i in subset) - 0.2 * len(subset))
    methods = [
        best_individual, exhaustive, sfs, sbs,
        plus_l_minus_r, bidirectional, sffs,
        simulated_annealing, genetic_algorithm, beam_search
    ]
    for method in methods:
        result = method(objective, 5, 2)
        assert len(result) == 2
        assert all(0 <= i < 5 for i in result)


def test_wrapper_objective_and_course_subset_criterion():
    from model_selection_toolbox.feature_selection import (
        WrapperObjective, relevance_redundancy_matrices, course_subset_criterion
    )
    X, y = make_classification(n_samples=100, n_features=5, n_informative=3,
                               n_redundant=0, random_state=23)
    objective = WrapperObjective(cv=3).fit_data(X, y)
    score = objective({0, 1})
    assert 0 <= score <= 1
    assert objective({0, 1}) == score
    relevance, redundancy = relevance_redundancy_matrices(X, y)
    assert course_subset_criterion({0, 1}, relevance, redundancy) >= 0
