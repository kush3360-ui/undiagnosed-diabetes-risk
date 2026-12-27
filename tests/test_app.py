from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from diabetes_risk import config as cfg
from diabetes_risk import dataset, train
from diabetes_risk.modeling import candidates

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def models_dir(fake_interim, tmp_path_factory):
    d = dataset.build(fake_interim)
    d = d[d.in_primary]
    cols, spec = candidates()["spline_logistic_C0.3"]
    out = tmp_path_factory.mktemp("m")
    joblib.dump({"model": train.fit(spec, d[cols].astype(float), d.y_diabetes.astype(int), d.w_fasting),
                 "columns": cols, "cutoff": 0.05, "average_risk": 0.04}, out / "model.joblib")
    return out


@pytest.mark.parametrize("sex", ["Female", "Male"])
def test_quiz_gives_a_result(models_dir, monkeypatch, sex):
    monkeypatch.setattr(cfg, "MODELS", models_dir)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value(sex).run()
    at.radio[1].set_value("Not sure")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 2 and at.metric[0].value.endswith("%")
