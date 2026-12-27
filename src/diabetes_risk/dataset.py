"""Join the NHANES tables in DuckDB and attach outcomes and the ADA quiz score."""

import json

import duckdb
import numpy as np
import pandas as pd

from . import config as cfg

# Columns the SQL reads; a column a cycle never asked is added as null.
NEEDED = {
    "demo": ["sdmvstra", "sdmvpsu", "wtmec2yr", "wtmecprp", "ridageyr", "riagendr", "ridreth1", "ridreth3", "ridexprg"],
    "diq": ["diq010", "diq050", "diq070"], "ghb": ["lbxgh", "wtph2yr"],
    "glu": ["lbxglu", "wtsaf2yr", "wtsafprp"], "bmx": ["bmxbmi"], "whq": ["whd010", "whd020"],
    "bpq": ["bpq020", "bpq060", "bpq080"], "mcq": ["mcq300c"], "rhq": ["rhq162"],
    "paq": ["paq650", "paq665", "pad790q", "pad810q"], "slq": ["sld012", "sld010h"],
    "smq": ["smq020"], "huq": ["huq010"],
}


def stack(table: str, interim=None) -> pd.DataFrame:
    interim = interim or cfg.INTERIM
    parts = []
    for cycle in cfg.CYCLES:
        df = pd.read_parquet(interim / cycle / f"{table.upper()}.parquet").rename(columns=str.lower)
        df = df.reindex(columns=["seqn", *NEEDED[table]]).astype("float64")
        if df["seqn"].duplicated().any():
            raise ValueError(f"{table} {cycle}: more than one row per person")
        parts.append(df.assign(cycle=cycle))
    return pd.concat(parts, ignore_index=True)


def ada_quiz_score(df: pd.DataFrame) -> pd.Series:
    """The seven-question ADA risk test. A question left blank scores 0, as on paper."""
    def yes(c):
        return df[c].fillna(0).eq(1).astype(int)

    age = np.select([df.age >= 60, df.age >= 50, df.age >= 40], [3, 2, 1], 0)
    weight = np.select([df.bmi >= 40, df.bmi >= 30, df.bmi >= 25], [3, 2, 1], 0)
    inactive = df["active"].eq(0).astype(int)
    return (age + weight + yes("male") + yes("gestational") + yes("family_history")
            + yes("hypertension") + inactive).astype(int)


def add_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    both = df.a1c.notna() & df.fpg.notna() & (df.w_fasting > 0)
    df["in_primary"] = df.undiagnosed_pool.fillna(False).astype(bool) & ~df.pregnant.fillna(False).astype(bool) & both
    dm = (df.a1c >= cfg.A1C_DIABETES) | (df.fpg >= cfg.FPG_DIABETES)
    pre = (df.a1c >= cfg.A1C_PREDIABETES) | (df.fpg >= cfg.FPG_PREDIABETES)
    df["y_diabetes"] = dm.where(both).astype("float")
    df["y_dysglycemia"] = pre.where(both).astype("float")
    df["y_a1c_only"] = (df.a1c >= cfg.A1C_DIABETES).where(df.a1c.notna()).astype("float")
    df["in_a1c"] = df.undiagnosed_pool.fillna(False).astype(bool) & ~df.pregnant.fillna(False).astype(bool) & df.a1c.notna() & (df.w_exam > 0)
    df["quiz_score"] = ada_quiz_score(df)
    df["role"] = df.cycle.map({c: v[3] for c, v in cfg.CYCLES.items()})
    # 2017-March 2020 covers 3.2 years and the others 2, but each cycle is analysed
    # as its own population, so weights are only rescaled to mean 1 within a cycle.
    for w in ("w_fasting", "w_exam"):
        df[w] = df[w] / df[w].where(df[w] > 0).groupby(df.cycle).transform("mean")
    df["psu_id"] = df.cycle + "/" + df.stratum.astype("Int64").astype(str) + "/" + df.psu.astype("Int64").astype(str)
    df["stratum_id"] = df.cycle + "/" + df.stratum.astype("Int64").astype(str)
    return df


def build(interim=None) -> pd.DataFrame:
    con = duckdb.connect()
    for t in NEEDED:
        con.register(f"raw_{t}", stack(t, interim))
    con.execute((cfg.ROOT / "sql" / "features.sql").read_text())
    df = con.execute("SELECT * FROM adults ORDER BY cycle, seqn").df()
    if df.duplicated(["cycle", "seqn"]).any():
        raise ValueError("join produced duplicate people")
    # DuckDB returns whole-number columns with blanks as nullable integers.
    nullable = [c for c in df if isinstance(df[c].dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_integer_dtype(df[c])]
    df[nullable] = df[nullable].astype("float64")
    return add_outcomes(df)


def main() -> None:
    df = build()
    df.to_parquet(cfg.DATASET, index=False)
    p = df[df.in_primary]
    flow = {c: {"adults_20plus": int(len(g)), "never_told": int(g.undiagnosed_pool.fillna(False).sum()),
                "with_both_blood_tests": int(g.in_primary.sum()),
                "undiagnosed_diabetes": int(g.loc[g.in_primary, "y_diabetes"].sum())}
            for c, g in df.groupby("cycle")}
    miss = p.groupby("cycle")[cfg.FEATURES].agg(lambda s: round(float(s.isna().mean()), 4)).to_dict("index")
    cfg.REPORTS.mkdir(exist_ok=True)
    (cfg.REPORTS / "data_flow.json").write_text(json.dumps({"flow": flow, "missing_share": miss}, indent=1))
    print(json.dumps(flow, indent=1))


if __name__ == "__main__":
    main()
