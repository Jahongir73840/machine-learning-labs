"""Custom sklearn transformers. Kept in their own module so the saved
preprocessor.joblib can be loaded again with `import transforms`."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class QuestionMarkToNaN(BaseEstimator, TransformerMixin):
    """Map the '?' missing token to NaN so SimpleImputer can fill it."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).astype(object)
        return X.mask(X == "?")

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip each numeric column to percentiles learned on the training data."""

    def __init__(self, lower=1.0, upper=99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanpercentile(X, self.lower, axis=0)
        self.high_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Add capital_net = capital-gain - capital-loss and hours_per_age = hours-per-week / (age - 16).

    Both are row-wise formulas with no fitted state, so they cannot leak test information.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["capital_net"] = X["capital-gain"] - X["capital-loss"]
        X["hours_per_age"] = X["hours-per-week"] / (X["age"] - 16)
        return X

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else input_features
        return np.asarray(list(names) + ["capital_net", "hours_per_age"], dtype=object)
