import numpy as np
import pandas as pd

from .validation import InputValidator


class EncodingToolbox:
    def __init__(self, drop_first=False):
        self.drop_first = drop_first
        self.categories_ = {}
        self.columns_ = None
        self.output_columns_ = None
        self.fitted_ = False

    def fit(self, df):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        self.columns_ = list(df.columns)
        self.categories_ = {}
        self.output_columns_ = []
        for col in self.columns_:
            series = df[col]
            if pd.api.types.is_bool_dtype(series):
                self.output_columns_.append(col)
            elif (
                pd.api.types.is_object_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
                or pd.api.types.is_string_dtype(series)
            ):
                if series.isna().any():
                    raise ValueError(f"Missing values in column: {col}")
                categories = list(pd.unique(series))
                if not categories:
                    raise ValueError(f"No categories in column: {col}")
                self.categories_[col] = categories
                selected = categories[1:] if self.drop_first else categories
                self.output_columns_.extend(f"{col}_{category}" for category in selected)
            else:
                self.output_columns_.append(col)
        self.fitted_ = True
        return self

    def transform(self, df):
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if list(df.columns) != self.columns_:
            raise ValueError("Input columns do not match fitted columns.")
        result = pd.DataFrame(index=df.index)
        for col in self.columns_:
            series = df[col]
            if col in self.categories_:
                if series.isna().any():
                    raise ValueError(f"Missing values in column: {col}")
                unknown = set(pd.unique(series)) - set(self.categories_[col])
                if unknown:
                    raise ValueError(f"Unknown categories in {col}: {unknown}")
                selected = self.categories_[col][1:] if self.drop_first else self.categories_[col]
                for category in selected:
                    result[f"{col}_{category}"] = (series == category).astype(int)
            elif pd.api.types.is_bool_dtype(series):
                if series.isna().any():
                    raise ValueError(f"Missing values in column: {col}")
                result[col] = series.astype(int)
            else:
                result[col] = series
        return result[self.output_columns_]

    def fit_transform(self, df):
        return self.fit(df).transform(df)


class NormalizationToolbox:
    def __init__(self, method="standard", feature_range=(0, 1)):
        if method not in ("standard", "minmax"):
            raise ValueError("method must be 'standard' or 'minmax'.")
        if len(feature_range) != 2 or feature_range[0] >= feature_range[1]:
            raise ValueError("Invalid feature_range.")
        self.method = method
        self.feature_range = feature_range
        self.mean_ = None
        self.std_ = None
        self.min_ = None
        self.scale_ = None
        self.n_features_ = None
        self.fitted_ = False

    def fit(self, X):
        X = InputValidator.validate_features(X)
        self.n_features_ = X.shape[1]
        if self.method == "standard":
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        else:
            self.min_ = np.min(X, axis=0)
            maximum = np.max(X, axis=0)
            data_range = maximum - self.min_
            self.scale_ = np.where(data_range == 0, 1.0, data_range)
        self.fitted_ = True
        return self

    def transform(self, X):
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")
        X = InputValidator.validate_features(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("Feature count does not match fitted data.")
        if self.method == "standard":
            return (X - self.mean_) / self.std_
        lower, upper = self.feature_range
        return ((X - self.min_) / self.scale_) * (upper - lower) + lower

    def inverse_transform(self, X_scaled):
        if not self.fitted_:
            raise RuntimeError("Call fit() before inverse_transform().")
        X_scaled = InputValidator.validate_features(X_scaled)
        if X_scaled.shape[1] != self.n_features_:
            raise ValueError("Feature count does not match fitted data.")
        if self.method == "standard":
            return X_scaled * self.std_ + self.mean_
        lower, upper = self.feature_range
        return ((X_scaled - lower) / (upper - lower)) * self.scale_ + self.min_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
