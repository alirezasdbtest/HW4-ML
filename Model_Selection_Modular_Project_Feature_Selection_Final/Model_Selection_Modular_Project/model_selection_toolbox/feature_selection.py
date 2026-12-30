"""
Feature selection utilities aligned with the course Feature Selection material.

Includes Filter criteria, subset-generation strategies, and a reusable
cross-validated Wrapper objective. Search functions operate on integer feature
indices and return sets of indices.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Iterable, Sequence
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

Subset = set[int]
Objective = Callable[[Subset], float]


def _as_frame(X):
    return X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))


def _validate_xy(X, y):
    frame = _as_frame(X)
    target = np.asarray(y)
    if frame.ndim != 2 or len(frame) != len(target):
        raise ValueError("X must be 2D and have the same number of rows as y.")
    if frame.shape[1] == 0 or len(target) < 2:
        raise ValueError("X and y must contain features and at least two samples.")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("X must contain only finite numeric values.")
    if pd.isna(target).any():
        raise ValueError("y must not contain missing values.")
    return frame, target


def pearson_feature_scores(X, y):
    """Absolute Pearson correlation between each numeric feature and y."""
    frame, target = _validate_xy(X, y)
    scores = {}
    for col in frame.columns:
        value = np.corrcoef(frame[col].to_numpy(float), target.astype(float))[0, 1]
        scores[col] = 0.0 if not np.isfinite(value) else abs(float(value))
    return pd.Series(scores, dtype=float).sort_values(ascending=False)


def interclass_distance_scores(X, y):
    """Two-class standardized mean separation, feature by feature."""
    frame, target = _validate_xy(X, y)
    classes = np.unique(target)
    if len(classes) != 2:
        raise ValueError("Interclass distance implementation requires two classes.")
    a = frame.loc[target == classes[0]].to_numpy(float)
    b = frame.loc[target == classes[1]].to_numpy(float)
    denom = np.sqrt(a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1) + 1e-12)
    scores = np.abs(a.mean(axis=0) - b.mean(axis=0)) / denom
    return pd.Series(scores, index=frame.columns).sort_values(ascending=False)


def mutual_information(x, y, bins=10):
    """Estimate I(X;Y) by quantile-binning a continuous feature."""
    x, y = np.asarray(x, float), np.asarray(y)
    if bins < 2:
        raise ValueError("bins must be at least 2.")
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1))[1:-1])
    xb = np.digitize(x, edges)
    score = 0.0
    for xv in np.unique(xb):
        for yv in np.unique(y):
            pxy = np.mean((xb == xv) & (y == yv))
            if pxy > 0:
                score += pxy * np.log2(pxy / (np.mean(xb == xv) * np.mean(y == yv)))
    return float(score)


def mutual_information_scores(X, y, bins=10):
    frame, target = _validate_xy(X, y)
    return pd.Series(
        {c: mutual_information(frame[c].to_numpy(), target, bins) for c in frame.columns}
    ).sort_values(ascending=False)


def entropy(y):
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def information_gain(x, y):
    """Best single-threshold information gain for a numeric feature."""
    x, y = np.asarray(x, float), np.asarray(y)
    values = np.unique(x)
    if len(values) < 2:
        return 0.0
    base = entropy(y)
    best = 0.0
    for threshold in (values[:-1] + values[1:]) / 2:
        left = x <= threshold
        if not left.any() or left.all():
            continue
        conditional = left.mean() * entropy(y[left]) + (~left).mean() * entropy(y[~left])
        best = max(best, base - conditional)
    return float(best)


def information_gain_scores(X, y):
    frame, target = _validate_xy(X, y)
    return pd.Series(
        {c: information_gain(frame[c].to_numpy(), target) for c in frame.columns}
    ).sort_values(ascending=False)


def relevance_redundancy_matrices(X, y):
    """Return absolute feature-class relevance and feature-feature correlation."""
    frame, target = _validate_xy(X, y)
    relevance = np.array([
        abs(np.corrcoef(frame.iloc[:, i].to_numpy(float), target.astype(float))[0, 1])
        for i in range(frame.shape[1])
    ])
    relevance = np.nan_to_num(relevance, nan=0.0)
    redundancy = np.abs(frame.corr().to_numpy())
    redundancy = np.nan_to_num(redundancy, nan=0.0)
    return relevance, redundancy


def course_subset_criterion(subset, relevance, redundancy, epsilon=1e-12):
    """
    Course relevance/redundancy criterion:
    sum_i |rho_ic| / sum_{i<j} |rho_ij|.
    For a singleton, use its relevance because the course denominator is zero.
    """
    indices = sorted(set(subset))
    if not indices:
        return 0.0
    numerator = float(np.sum(relevance[indices]))
    denominator = sum(redundancy[i, j] for i, j in combinations(indices, 2))
    if denominator <= epsilon:
        return numerator
    return numerator / denominator


def best_individual(J: Objective, D: int, d: int) -> Subset:
    _check_dimensions(D, d)
    return set(sorted(range(D), key=lambda i: J({i}), reverse=True)[:d])


def exhaustive(J: Objective, D: int, d: int) -> Subset:
    _check_dimensions(D, d)
    return set(max(combinations(range(D), d), key=lambda s: J(set(s))))


def _check_dimensions(D, d):
    if D < 1 or not 1 <= d <= D:
        raise ValueError("Require D >= 1 and 1 <= d <= D.")


def add_best(J, subset, pool):
    candidates = sorted(set(pool) - set(subset))
    if not candidates:
        raise ValueError("No feature remains to add.")
    return set(subset) | {max(candidates, key=lambda f: J(set(subset) | {f}))}


def remove_worst(J, subset, pool=None):
    subset = set(subset)
    candidates = sorted(subset if pool is None else set(pool) & subset)
    if not candidates:
        raise ValueError("No feature is available to remove.")
    return subset - {max(candidates, key=lambda f: J(subset - {f}))}


def sfs(J, D, d):
    _check_dimensions(D, d)
    subset = set()
    while len(subset) < d:
        subset = add_best(J, subset, range(D))
    return subset


def sbs(J, D, d):
    _check_dimensions(D, d)
    subset = set(range(D))
    while len(subset) > d:
        subset = remove_worst(J, subset)
    return subset


def plus_l_minus_r(J, D, d, L=3, R=2):
    _check_dimensions(D, d)
    if L < 1 or R < 1 or L == R:
        raise ValueError("L and R must be positive and different.")
    forward = L > R
    subset = set() if forward else set(range(D))
    # Apply alternating additions/deletions while respecting the target size.
    while len(subset) != d:
        operations = (("add", L), ("remove", R)) if forward else (("remove", R), ("add", L))
        changed = False
        for operation, count in operations:
            for _ in range(count):
                if operation == "add" and len(subset) < d:
                    subset = add_best(J, subset, range(D)); changed = True
                elif operation == "remove" and len(subset) > d:
                    subset = remove_worst(J, subset); changed = True
        if not changed:
            break
    while len(subset) > d:
        subset = remove_worst(J, subset)
    while len(subset) < d:
        subset = add_best(J, subset, range(D))
    return subset


def bidirectional(J, D, d):
    _check_dimensions(D, d)
    forward, backward = set(), set(range(D))
    while len(forward) < d:
        forward = add_best(J, forward, backward)
        candidates = backward - forward
        if len(backward) > d and candidates:
            backward = remove_worst(J, backward, candidates)
    return forward


def sffs(J, D, d):
    """Sequential Floating Forward Selection with conditional backward steps."""
    _check_dimensions(D, d)
    subset, best_by_size = set(), {0: set()}
    while len(subset) < d:
        subset = add_best(J, subset, range(D))
        best_by_size[len(subset)] = set(subset)
        while len(subset) > 1:
            candidate = remove_worst(J, subset)
            size = len(candidate)
            if size in best_by_size and J(candidate) > J(best_by_size[size]):
                subset = candidate
                best_by_size[size] = set(candidate)
            else:
                break
    return best_by_size.get(d, subset)


def _swap(subset, D, rng):
    return (set(subset) - {int(rng.choice(sorted(subset)))}) | {
        int(rng.choice(sorted(set(range(D)) - set(subset))))
    }


def simulated_annealing(J, D, d, temperature=0.05, cooling=0.99, iterations=500, seed=42):
    _check_dimensions(D, d)
    if temperature <= 0 or not 0 < cooling < 1 or iterations < 1:
        raise ValueError("Invalid annealing parameters.")
    rng = np.random.default_rng(seed)
    current = set(rng.choice(D, d, replace=False).tolist())
    best = set(current)
    temp = float(temperature)
    for _ in range(iterations):
        candidate = _swap(current, D, rng)
        delta = J(candidate) - J(current)
        if delta >= 0 or rng.random() < math.exp(max(-700.0, delta / temp)):
            current = candidate
        if J(current) > J(best):
            best = set(current)
        temp *= cooling
    return best


def genetic_algorithm(J, D, d, population=30, generations=30, mutation_probability=0.3, seed=42):
    _check_dimensions(D, d)
    if population < 2 or generations < 1 or not 0 <= mutation_probability <= 1:
        raise ValueError("Invalid genetic algorithm parameters.")
    rng = np.random.default_rng(seed)
    pop = [set(rng.choice(D, d, replace=False).tolist()) for _ in range(population)]
    for _ in range(generations):
        pop.sort(key=J, reverse=True)
        weights = np.arange(population, 0, -1, dtype=float)
        weights /= weights.sum()
        children = [set(pop[0])]
        while len(children) < population:
            i, j = rng.choice(population, 2, replace=False, p=weights)
            union = sorted(pop[i] | pop[j])
            child = set(rng.choice(union, d, replace=False).tolist()) if len(union) >= d else set(pop[i])
            if rng.random() < mutation_probability:
                child = _swap(child, D, rng)
            children.append(child)
        pop = children
    return max(pop, key=J)


def beam_search(J, D, d, width=3):
    _check_dimensions(D, d)
    if width < 1:
        raise ValueError("width must be positive.")
    beam = [frozenset()]
    for _ in range(d):
        candidates = {s | {f} for s in beam for f in range(D) if f not in s}
        beam = sorted(candidates, key=lambda s: (J(set(s)), tuple(sorted(s))), reverse=True)[:width]
    return set(beam[0])


class WrapperObjective:
    """Cross-validated estimator score for feature subsets (higher is better)."""
    def __init__(self, estimator=None, cv=5, scoring="accuracy", task="classification", random_state=42):
        self.estimator = estimator or make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        )
        self.cv = cv
        self.scoring = scoring
        self.task = task
        self.random_state = random_state
        self.X = None
        self.y = None
        self._cache = {}

    def fit_data(self, X, y):
        self.X, self.y = _validate_xy(X, y)
        self._cache.clear()
        return self

    def __call__(self, subset):
        indices = tuple(sorted(set(subset)))
        if not indices:
            return 0.0
        if self.X is None:
            raise RuntimeError("Call fit_data(X, y) before evaluating subsets.")
        if indices in self._cache:
            return self._cache[indices]
        if self.task == "classification":
            splitter = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        elif self.task == "regression":
            splitter = KFold(self.cv, shuffle=True, random_state=self.random_state)
        else:
            raise ValueError("task must be classification or regression.")
        scores = cross_val_score(
            self.estimator, self.X.iloc[:, list(indices)], self.y,
            cv=splitter, scoring=self.scoring, n_jobs=-1
        )
        score = float(np.mean(scores))
        self._cache[indices] = score
        return score

    @property
    def evaluations(self):
        return len(self._cache)
