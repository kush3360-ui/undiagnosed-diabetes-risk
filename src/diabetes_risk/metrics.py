"""Survey-weighted metrics and design-based bootstrap intervals."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def auc(y, s, w):
    return roc_auc_score(y, s, sample_weight=w)


def ap(y, s, w):
    return average_precision_score(y, s, sample_weight=w)


def at_threshold(y, flag, w):
    y, flag, w = np.asarray(y, bool), np.asarray(flag, bool), np.asarray(w, float)
    tp, fp = w[y & flag].sum(), w[~y & flag].sum()
    fn, tn = w[y & ~flag].sum(), w[~y & ~flag].sum()
    flagged = tp + fp
    return {"flagged": flagged / w.sum(), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "ppv": tp / flagged if flagged else np.nan, "tests_per_case": flagged / tp if tp else np.nan}


def threshold_for_share(score, w, share):
    """Lowest cutoff that flags at most `share` of the weighted population."""
    order = np.argsort(-np.asarray(score), kind="stable")
    s, cw = np.asarray(score)[order], np.cumsum(np.asarray(w)[order]) / np.sum(w)
    last = np.r_[s[1:] != s[:-1], True]  # keep tied scores together
    ok = np.where(last & (cw <= share + 1e-12))[0]
    return s[ok[-1]] if len(ok) else np.inf


def calibration(y, p, w):
    """Observed/expected ratio, plus logistic intercept and slope (ideal 1, 0, 1)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=1e9, max_iter=1000).fit(z.reshape(-1, 1), y, sample_weight=w)
    return {"observed": np.average(y, weights=w), "expected": np.average(p, weights=w),
            "oe_ratio": np.average(y, weights=w) / np.average(p, weights=w), "slope": m.coef_[0, 0]}


def calibration_bins(y, p, w, n=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "w": np.asarray(w)}).sort_values("p")
    d["bin"] = np.minimum((d.w.cumsum() / d.w.sum() * n).astype(int), n - 1)
    return pd.DataFrame([{"bin": b, "predicted": np.average(g.p, weights=g.w), "observed": np.average(g.y, weights=g.w),
                          "n": len(g), "cases": int(g.y.sum())} for b, g in d.groupby("bin")])


def net_benefit(y, p, w, t):
    flag = np.asarray(p) >= t
    y, w = np.asarray(y, bool), np.asarray(w)
    return (w[y & flag].sum() - w[~y & flag].sum() * t / (1 - t)) / w.sum()


def replicate_weights(stratum, psu, w, reps, seed):
    """Rao-Wu bootstrap: resample whole sampling units inside each stratum.

    People from the same area resemble each other, so resampling individuals
    would make the intervals look narrower than they are.
    """
    rng = np.random.default_rng(seed)
    units = pd.DataFrame({"s": np.asarray(stratum), "u": np.asarray(psu)})
    codes, uniq = pd.factorize(units.u)
    unit_stratum = units.drop_duplicates("u").set_index("u").s.reindex(uniq).to_numpy()
    mult = np.ones((reps, len(uniq)))
    for s in np.unique(unit_stratum):
        idx = np.where(unit_stratum == s)[0]
        n = len(idx)
        if n < 2:
            continue
        draws = rng.multinomial(n - 1, np.full(n, 1 / n), size=reps)
        mult[:, idx] = draws * n / (n - 1)
    return mult[:, codes] * np.asarray(w)


def interval(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]
