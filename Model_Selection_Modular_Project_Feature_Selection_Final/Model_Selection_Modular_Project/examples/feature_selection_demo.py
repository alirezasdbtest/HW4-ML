"""Run a compact Filter and Wrapper feature-selection demonstration."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_selection_toolbox.feature_selection import (
    pearson_feature_scores, interclass_distance_scores,
    mutual_information_scores, information_gain_scores,
    WrapperObjective, sfs, sbs
)


def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    filters = {
        "Pearson": pearson_feature_scores(X_train, y_train),
        "Interclass distance": interclass_distance_scores(X_train, y_train),
        "Mutual information": mutual_information_scores(X_train, y_train),
        "Information gain": information_gain_scores(X_train, y_train),
    }
    print("FILTER TOP FEATURES")
    for name, scores in filters.items():
        print(f"\n{name}\n{scores.head(10).to_string()}")

    estimator = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000)
    )
    objective = WrapperObjective(estimator=estimator, cv=5).fit_data(X_train, y_train)
    selected = {
        "SFS": sfs(objective, X_train.shape[1], 10),
        "SBS": sbs(objective, X_train.shape[1], 10),
    }
    print("\nWRAPPER RESULTS")
    for name, indices in selected.items():
        cols = X_train.columns[sorted(indices)].tolist()
        print(name, "CV accuracy:", round(objective(indices), 4), "features:", cols)


if __name__ == "__main__":
    main()
