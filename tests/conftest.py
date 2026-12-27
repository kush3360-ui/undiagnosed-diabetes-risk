import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diabetes_risk import config as cfg  # noqa: E402


@pytest.fixture(scope="session")
def fake_interim(tmp_path_factory):
    """Made-up survey tables with NHANES column names and codes. Not real people."""
    root, rng = tmp_path_factory.mktemp("interim"), np.random.default_rng(0)
    for k, cycle in enumerate(cfg.CYCLES):
        n, extra, pre = 1500, cycle == "2021-2023", cycle == "2017-2020"
        seqn = np.arange(n) + 10000 * (k + 1)
        age, sex = rng.integers(12, 81, n), rng.integers(1, 3, n)
        height, weight = rng.normal(67, 4, n).round(), rng.normal(185, 40, n).round()
        bmi = 703 * weight / height**2
        logit = -6 + 0.05 * (age - 40) + 0.12 * (bmi - 27)
        sick = rng.random(n) < 1 / (1 + np.exp(-logit - 1.5))
        a1c, fpg = np.where(sick, 7.2, 5.4), np.where(sick, 140, 95)
        yn = lambda p: np.where(rng.random(n) < p, 1, 2)  # noqa: E731
        t = {
            "DEMO": dict(SDMVSTRA=rng.integers(1, 9, n) + 100 * k, SDMVPSU=rng.integers(1, 3, n), RIDAGEYR=age, RIAGENDR=sex,
                         RIDRETH1=rng.integers(1, 6, n), RIDEXPRG=np.where((sex == 2) & (rng.random(n) < .02), 1, np.nan),
                         **({"WTMECPRP": rng.uniform(1e3, 5e4, n)} if pre else {"WTMEC2YR": rng.uniform(1e3, 5e4, n)})),
            "DIQ": dict(DIQ010=np.where(rng.random(n) < .1, 1, 2), DIQ050=2, DIQ070=np.nan),
            "GHB": dict(LBXGH=a1c, **({"WTPH2YR": rng.uniform(1e3, 5e4, n)} if extra else {})),
            "GLU": dict(LBXGLU=fpg, **{"WTSAFPRP" if pre else "WTSAF2YR": rng.uniform(0, 5e4, n) * (rng.random(n) < .95)}),
            "BMX": dict(BMXBMI=bmi), "WHQ": dict(WHD010=height, WHD020=np.where(rng.random(n) < .02, 9999, weight)),
            "BPQ": dict(BPQ020=yn(.3), BPQ080=yn(.3)),
            "MCQ": {} if extra else dict(MCQ300C=np.where(rng.random(n) < .02, 9, yn(.4))),
            "RHQ": {} if extra else dict(RHQ162=np.where(sex == 2, yn(.08), np.nan)),
            "PAQ": dict(PAD790Q=rng.integers(0, 4, n), PAD810Q=0) if extra else dict(PAQ650=yn(.3), PAQ665=yn(.4)),
            "SLQ": {"SLD012" if k >= 4 else "SLD010H": rng.integers(4, 11, n)},
            "SMQ": dict(SMQ020=yn(.4)), "HUQ": dict(HUQ010=rng.integers(1, 6, n)),
        }
        (root / cycle).mkdir()
        for name, cols in t.items():
            pd.DataFrame({"SEQN": seqn, **cols}).to_parquet(root / cycle / f"{name}.parquet", index=False)
    return root
