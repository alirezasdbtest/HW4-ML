import pandas as pd
from sklearn.datasets import make_classification, make_regression


def make_regression_demo(n_samples=500, n_features=4, noise=15.0, random_state=42):
    return make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        noise=noise,
        random_state=random_state
    )


def make_classification_demo(n_samples=600, n_features=8, random_state=42):
    return make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features - 2),
        n_redundant=1,
        n_classes=2,
        random_state=random_state
    )


def load_csv_dataset(path, target_column):
    frame = pd.read_csv(path)
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    y = frame[target_column].to_numpy()
    X = frame.drop(columns=[target_column])
    if X.select_dtypes(exclude="number").shape[1] > 0:
        raise ValueError("CSV features must be numeric. Encode categorical columns before model selection.")
    return X.to_numpy(), y
