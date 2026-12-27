"""Candidate models. All take the raw quiz answers, with blanks allowed."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from . import config as cfg

CONTINUOUS = ["age", "bmi", "sleep_hours"]


class BoostedTrees(ClassifierMixin, BaseEstimator):
    """LightGBM that can only raise risk as age or BMI goes up."""

    def __init__(self, leaves=7, rounds=200, rate=0.03, min_child=80, l2=5.0):
        self.leaves, self.rounds, self.rate, self.min_child, self.l2 = leaves, rounds, rate, min_child, l2

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.array([0, 1])
        self.columns_ = list(X.columns)
        mono = [1 if c in ("age", "bmi") else 0 for c in self.columns_]
        self.booster_ = lgb.train(
            {"objective": "binary", "num_leaves": self.leaves, "learning_rate": self.rate,
             "min_data_in_leaf": self.min_child, "lambda_l2": self.l2, "bagging_fraction": 0.8, "bagging_freq": 1,
             "feature_fraction": 0.8, "monotone_constraints": mono, "verbosity": -1, "seed": cfg.SEED,
             "deterministic": True, "force_row_wise": True, "num_threads": 2},
            lgb.Dataset(X.astype(float), label=np.asarray(y), weight=sample_weight), self.rounds)
        return self

    def predict_proba(self, X):
        p = self.booster_.predict(X[self.columns_].astype(float), num_threads=1)
        return np.column_stack([1 - p, p])


def logistic(columns, splines=False, C=1.0):
    cont = [c for c in CONTINUOUS if c in columns]
    rest = [c for c in columns if c not in cont]
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if splines:
        steps = [SimpleImputer(strategy="median"), SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"), StandardScaler()]
    prep = ColumnTransformer([
        ("cont", make_pipeline(*steps), cont),
        ("rest", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True), StandardScaler()), rest)])
    return make_pipeline(prep, LogisticRegression(C=C, max_iter=5000))


def candidates():
    """name -> (columns, unfitted model)"""
    q, f = cfg.QUIZ_ITEMS, cfg.FEATURES
    out = {"logistic_quiz_items": (q, logistic(q)), "logistic_all_items": (f, logistic(f))}
    for C in (0.03, 0.3):
        out[f"spline_logistic_C{C}"] = (f, logistic(f, splines=True, C=C))
    for leaves in (4, 8):
        for rounds in (150, 300):
            out[f"lightgbm_l{leaves}_r{rounds}"] = (f, BoostedTrees(leaves=leaves, rounds=rounds))
    return out


def predict(model, columns, df: pd.DataFrame):
    return model.predict_proba(df[columns].astype(float))[:, 1]
