"""Load one pinned, fictional dataset. Never accept user uploads."""

import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/ibm.csv"
URL = (
    "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/"
    "13287d5f717dc978eda249aef4665e04c7cec8b0/data/emp_attrition.csv"
)
DIGEST = "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659"
CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
NUMERIC = [
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]
FEATURES = NUMERIC + CATEGORICAL


def verify(raw: bytes) -> None:
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError(
            "Unexpected CSV checksum. Verify the source and remove any corrupted cache."
        )


def load() -> tuple[pd.DataFrame, pd.Series]:
    if CACHE.exists():
        raw = CACHE.read_bytes()
    else:
        with urlopen(URL, timeout=45) as stream:
            raw = stream.read()
        verify(raw)
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(raw)
    verify(raw)
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    if len(df) != 1470 or not df.EmployeeNumber.is_unique or df.isna().any().any():
        raise ValueError("Expected 1,470 distinct complete records")
    if set(df.Attrition) != {"Yes", "No"}:
        raise ValueError("Unexpected target labels")
    return df[FEATURES], df.Attrition.eq("Yes").astype(int)
