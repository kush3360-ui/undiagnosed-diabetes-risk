import json

import numpy as np
import pandas as pd
import pytest

from diabetes_risk import config as cfg
from diabetes_risk import dataset, explain, train
from diabetes_risk import metrics as M


def person(**kw):
    base = dict(age=30, male=0, gestational=0, family_history=0, hypertension=0, active=1, bmi=22)
    return pd.DataFrame([{**base, **kw}])


@pytest.mark.parametrize("answers,score", [
    ({}, 0), ({"age": 39}, 0), ({"age": 40}, 1), ({"age": 50}, 2), ({"age": 60}, 3), ({"male": 1}, 1), ({"gestational": 1}, 1),
    ({"family_history": 1}, 1), ({"hypertension": 1}, 1), ({"active": 0}, 1), ({"bmi": 25}, 1), ({"bmi": 30}, 2), ({"bmi": 40}, 3),
    ({"family_history": np.nan, "active": np.nan, "bmi": np.nan}, 0),
    (dict(age=70, male=1, family_history=1, hypertension=1, active=0, bmi=45), 10)])
def test_ada_quiz_points(answers, score):
    assert dataset.ada_quiz_score(person(**answers)).iloc[0] == score


@pytest.fixture(scope="module")
def built(fake_interim):
    return dataset.build(fake_interim)


def test_dataset_rules(built):
    p = built[built.in_primary]
    assert built.age.min() >= 20 and not built.duplicated(["cycle", "seqn"]).any()
    assert not p.told_diabetes.eq(1).any() and not p.pregnant.fillna(False).any()
    assert p[["a1c", "fpg", "y_diabetes"]].notna().all().all() and (p.w_fasting > 0).all()
    assert (p.y_diabetes == ((p.a1c >= 6.5) | (p.fpg >= 126))).all()
    assert built.loc[built.role == "extra", "family_history"].isna().all()
    assert built.loc[(built.role == "extra") & (built.male == 0), "gestational"].isna().all()
    assert built.bmi.max() < 100  # "don't know" codes did not leak into BMI


def test_no_blood_or_race_in_features():
    assert not {"a1c", "fpg", "race", "told_diabetes"} & set(cfg.FEATURES)


def test_threshold_never_flags_more_than_allowed():
    s, w = np.array([5, 5, 4, 3, 3, 1.0]), np.ones(6)
    assert (s >= M.threshold_for_share(s, w, 0.6)).sum() == 3


def test_replicate_weights_keep_units_whole():
    s, u = np.repeat(["a", "b"], 4), np.array(["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"])
    r = M.replicate_weights(s, u, np.ones(8), 50, 0)
    assert (r[:, 0] == r[:, 1]).all() and np.allclose(r[:, :4].sum(1), 4)


def test_end_to_end(built, tmp_path, monkeypatch):
    for k in ("MODELS", "REPORTS"):
        monkeypatch.setattr(cfg, k, tmp_path / k)
    monkeypatch.setattr(cfg, "DATASET", tmp_path / "d.parquet")
    monkeypatch.setattr(train, "REPS", 30)
    monkeypatch.setattr(train.compare, "__defaults__", (30,))
    built.to_parquet(cfg.DATASET)
    train.main()
    m = json.loads((cfg.REPORTS / "metrics.json").read_text())
    assert m["test_2017_2020"]["model"]["auc"] > 0.7
    same = m["test_2017_2020"]["model_same_number_of_tests"]["flagged"]
    assert same <= m["test_2017_2020"]["quiz"]["flagged"] + 1e-9
    import joblib
    b = joblib.load(cfg.MODELS / "model.joblib")
    a = {**explain.REFERENCE, "age": 70, "bmi": 38, "family_history": None}
    assert 0 < explain.risk(b, a) < 1
    assert explain.reasons(b, a)[0][1] > 0
