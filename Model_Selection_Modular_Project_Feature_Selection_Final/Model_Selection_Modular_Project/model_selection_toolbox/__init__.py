from .classification import LogisticRegressionScratch
from .preprocessing import EncodingToolbox, NormalizationToolbox
from .regression import ClosedFormToolbox, GradientDescentToolbox, HoughTransformToolbox
from .registry import ModelRegistry, create_default_registry
from .search import ModelSelector, SelectionResult
from .cross_validation import make_cv_splitter, compare_cv_methods, compare_fold_counts
from .diagnostics import plot_learning_curve, diagnose_bias_variance, diagnose_learning_curve, suggest_diagnostic_actions

__all__ = [
    "ClosedFormToolbox",
    "EncodingToolbox",
    "GradientDescentToolbox",
    "HoughTransformToolbox",
    "LogisticRegressionScratch",
    "ModelRegistry",
    "ModelSelector",
    "NormalizationToolbox",
    "SelectionResult",
    "create_default_registry",
    "make_cv_splitter",
    "compare_cv_methods",
    "compare_fold_counts",
    "plot_learning_curve",
    "diagnose_bias_variance",
    "diagnose_learning_curve",
    "suggest_diagnostic_actions",
    "pearson_feature_scores",
    "interclass_distance_scores",
    "mutual_information",
    "mutual_information_scores",
    "entropy",
    "information_gain",
    "information_gain_scores",
    "relevance_redundancy_matrices",
    "course_subset_criterion",
    "best_individual",
    "exhaustive",
    "sfs",
    "sbs",
    "plus_l_minus_r",
    "bidirectional",
    "sffs",
    "simulated_annealing",
    "genetic_algorithm",
    "beam_search",
    "WrapperObjective",
]


# Feature selection utilities
from .feature_selection import (
    pearson_feature_scores,
    interclass_distance_scores,
    mutual_information,
    mutual_information_scores,
    entropy,
    information_gain,
    information_gain_scores,
    relevance_redundancy_matrices,
    course_subset_criterion,
    best_individual,
    exhaustive,
    sfs,
    sbs,
    plus_l_minus_r,
    bidirectional,
    sffs,
    simulated_annealing,
    genetic_algorithm,
    beam_search,
    WrapperObjective,
)
