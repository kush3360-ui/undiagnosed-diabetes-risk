"""Choose a model on 2007-2016, then score 2017-March 2020 once."""

import json

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from . import config as cfg
from . import metrics as M
from .modeling import candidates, predict

REPS = 1000


def fit(model, X, y, w):
    if hasattr(model, "steps"):
        return clone(model).fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return clone(model).fit(X, y, sample_weight=w)


def out_of_fold(model, columns, df, y, w):
    """Whole sampling units stay together, so neighbours never straddle a fold."""
    X, p = df[columns].astype(float), np.zeros(len(df))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=cfg.SEED).split(X, y, df.psu_id):
        p[b] = fit(model, X.iloc[a], y[a], w[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def compare(df, p, y, w, cutoff, reps=REPS):
    """Model against the ADA quiz on the same people."""
    quiz = df.quiz_score.to_numpy()
    flag_q = quiz >= cfg.QUIZ_CUTOFF
    share = np.average(flag_q, weights=w)
    same = p >= M.threshold_for_share(p, w, share)
    out = {"n": len(df), "cases": int(y.sum()), "prevalence": float(np.average(y, weights=w)),
           "quiz": {"auc": M.auc(y, quiz, w), "ap": M.ap(y, quiz, w), **M.at_threshold(y, flag_q, w)},
           "model": {"auc": M.auc(y, p, w), "ap": M.ap(y, p, w), "brier": float(np.average((p - y) ** 2, weights=w)),
                     **M.at_threshold(y, p >= cutoff, w)},
           "model_same_number_of_tests": M.at_threshold(y, same, w),
           "calibration": M.calibration(y, p, w)}
    boot = {k: [] for k in ("quiz_auc", "model_auc", "auc_gain", "quiz_sens", "model_sens_same_tests", "sens_gain", "oe_ratio")}
    for rw in M.replicate_weights(df.stratum_id, df.psu_id, w, reps, cfg.SEED):
        if rw[y == 1].sum() == 0:
            continue
        a, b = M.auc(y, quiz, rw), M.auc(y, p, rw)
        sq = M.at_threshold(y, flag_q, rw)
        sm = M.at_threshold(y, p >= M.threshold_for_share(p, rw, sq["flagged"]), rw)
        for k, v in zip(boot, (a, b, b - a, sq["sensitivity"], sm["sensitivity"], sm["sensitivity"] - sq["sensitivity"],
                               np.average(y, weights=rw) / np.average(p, weights=rw))):
            boot[k].append(v)
    out["ci95"] = {k: M.interval(v) for k, v in boot.items()}
    return out


def subgroups(df, p, y, w, cutoff):
    groups = {"Sex": df.male.map({1: "Men", 0: "Women"}),
              "Age": pd.cut(df.age, [19, 39, 59, 200], labels=["20-39", "40-59", "60+"]).astype(str),
              "Race": df.race}
    rows = []
    for kind, g in groups.items():
        for name in sorted(g.unique()):
            k = (g == name).to_numpy()
            if y[k].sum() < 10:  # too few cases for a rate to mean anything
                rows.append({"kind": kind, "group": name, "n": int(k.sum()), "cases": int(y[k].sum())})
                continue
            q = df.quiz_score.to_numpy()[k]
            mq, mm = M.at_threshold(y[k], q >= cfg.QUIZ_CUTOFF, w[k]), M.at_threshold(y[k], p[k] >= cutoff, w[k])
            rw = M.replicate_weights(df.stratum_id, df.psu_id, w, 500, cfg.SEED)[:, k]
            sens = [M.at_threshold(y[k], p[k] >= cutoff, r)["sensitivity"] for r in rw if r[y[k] == 1].sum() > 0]
            rows.append({"kind": kind, "group": name, "n": int(k.sum()), "cases": int(y[k].sum()),
                         "prevalence": float(np.average(y[k], weights=w[k])),
                         "auc_quiz": M.auc(y[k], q, w[k]), "auc_model": M.auc(y[k], p[k], w[k]),
                         "sens_quiz": mq["sensitivity"], "sens_model": mm["sensitivity"], "sens_model_ci": M.interval(sens),
                         "flagged_quiz": mq["flagged"], "flagged_model": mm["flagged"],
                         "oe_ratio": M.calibration(y[k], p[k], w[k])["oe_ratio"]})
    return rows


def arrays(df, target="y_diabetes", weight="w_fasting"):
    return df[target].to_numpy(int), df[weight].to_numpy(float)


def main() -> None:
    data = pd.read_parquet(cfg.DATASET)
    prim = data[data.in_primary]
    tr = prim[prim.role == "train"].reset_index(drop=True)
    te = prim[prim.role == "test"].reset_index(drop=True)
    ex = prim[prim.role == "extra"].reset_index(drop=True)
    y, w = arrays(tr)

    models = candidates()
    oof = dict(zip(models, Parallel(n_jobs=4)(delayed(out_of_fold)(m, c, tr, y, w) for c, m in models.values())))
    cv = {k: {"auc": M.auc(y, p, w), "ap": M.ap(y, p, w),
              "log_loss": float(-np.average(np.log(np.where(y == 1, p, 1 - p)), weights=w)),
              "slope": M.calibration(y, p, w)["slope"]} for k, p in oof.items()}
    cv["ada_quiz"] = {"auc": M.auc(y, tr.quiz_score, w), "ap": M.ap(y, tr.quiz_score, w)}
    # Log loss rewards both ranking and honest probabilities, which the app needs.
    best = min(models, key=lambda k: cv[k]["log_loss"])
    columns, spec = models[best]
    share = np.average(tr.quiz_score >= cfg.QUIZ_CUTOFF, weights=w)
    cutoff = float(M.threshold_for_share(oof[best], w, share))
    model = fit(spec, tr[columns].astype(float), y, w)
    base_cols, base_spec = models["logistic_quiz_items"]
    base = fit(base_spec, tr[base_cols].astype(float), y, w)

    result = {"chosen": best, "cutoff": cutoff, "cv_2007_2016": cv, "train": {"n": len(tr), "cases": int(y.sum())}}
    preds = []
    for name, d in (("test_2017_2020", te), ("extra_2021_2023", ex)):
        yy, ww = arrays(d)
        p = predict(model, columns, d)
        result[name] = compare(d, p, yy, ww, cutoff)
        result[name]["logistic_quiz_items_auc"] = M.auc(yy, predict(base, base_cols, d), ww)
        preds.append(d[["cycle", "seqn", "quiz_score"]].assign(y=yy, w=ww, p=p))
        if name == "test_2017_2020":
            result["subgroups"] = subgroups(d, p, yy, ww, cutoff)
            result["calibration_bins"] = M.calibration_bins(yy, p, ww).to_dict("records")
            result["net_benefit"] = [
                {"threshold": t, "model": M.net_benefit(yy, p, ww, t),
                 "quiz": M.net_benefit(yy, np.where(d.quiz_score >= cfg.QUIZ_CUTOFF, 1.0, 0.0), ww, t),
                 "test_everyone": M.net_benefit(yy, np.ones(len(d)), ww, t)}
                for t in np.round(np.arange(0.01, 0.151, 0.005), 3)]
            result["also_finds_prediabetes"] = {
                "quiz_auc": M.auc(d.y_dysglycemia.astype(int), d.quiz_score, ww), "model_auc": M.auc(d.y_dysglycemia.astype(int), p, ww)}
            measured = d.assign(bmi=d.bmi_measured)
            result["with_measured_bmi_auc"] = M.auc(yy, predict(model, columns, measured), ww)
    a1c = data[data.in_a1c & (data.role == "test")].reset_index(drop=True)
    yy, ww = arrays(a1c, "y_a1c_only", "w_exam")
    pq, pm = a1c.quiz_score.to_numpy(), predict(model, columns, a1c)
    gains = [M.auc(yy, pm, r) - M.auc(yy, pq, r) for r in M.replicate_weights(a1c.stratum_id, a1c.psu_id, ww, REPS, cfg.SEED)]
    result["a1c_only_definition"] = {"auc_gain_ci95": M.interval(gains), "n": len(a1c), "cases": int(yy.sum()), "quiz_auc": M.auc(yy, pq, ww),
                                     "model_auc": M.auc(yy, pm, ww)}

    cfg.MODELS.mkdir(exist_ok=True)
    cfg.REPORTS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "columns": columns, "cutoff": cutoff, "name": best,
                 "average_risk": result["test_2017_2020"]["prevalence"]}, cfg.MODELS / "model.joblib")
    pd.concat(preds).to_parquet(cfg.REPORTS / "holdout_predictions.parquet", index=False)
    (cfg.REPORTS / "metrics.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: result[k] for k in ("chosen", "test_2017_2020", "extra_2021_2023")}, indent=1, default=float))


if __name__ == "__main__":
    main()
