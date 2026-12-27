"""Paths, survey cycles and design choices, fixed before looking at any results."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
DATASET = ROOT / "data" / "nhanes_adults.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"

# cycle -> (first year used in CDC URLs, file prefix, file suffix, role)
# 2007 is the first cycle with the activity questions used through 2020.
# 2017-2018 is not listed because 2017-March 2020 already contains those people.
CYCLES = {
    "2007-2008": (2007, "", "_E", "train"),
    "2009-2010": (2009, "", "_F", "train"),
    "2011-2012": (2011, "", "_G", "train"),
    "2013-2014": (2013, "", "_H", "train"),
    "2015-2016": (2015, "", "_I", "train"),
    "2017-2020": (2017, "P_", "", "test"),
    # 2021-2023 dropped the family history and gestational diabetes questions,
    # so it is a secondary check, not the headline test.
    "2021-2023": (2021, "", "_L", "extra"),
}
TABLES = ["DEMO", "DIQ", "GHB", "GLU", "BMX", "WHQ", "BPQ", "MCQ", "RHQ", "PAQ", "SLQ", "SMQ", "HUQ"]

# Diagnostic cutoffs (ADA): diabetes, then prediabetes.
A1C_DIABETES, FPG_DIABETES = 6.5, 126
A1C_PREDIABETES, FPG_PREDIABETES = 5.7, 100

QUIZ_CUTOFF = 5  # "5 or higher" on the ADA risk test
QUIZ_ITEMS = ["age", "male", "gestational", "family_history", "hypertension", "active", "bmi"]
EXTRA_ITEMS = ["high_cholesterol", "ever_smoked", "sleep_hours", "general_health"]
FEATURES = QUIZ_ITEMS + EXTRA_ITEMS
SEED = 42


def file_stem(cycle: str, table: str) -> str:
    _, prefix, suffix, _ = CYCLES[cycle]
    return f"{prefix}{table}{suffix}"
