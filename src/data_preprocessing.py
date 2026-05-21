"""
data_preprocessing.py
---------------------
Handles all data cleaning, feature engineering, and encoding steps.
Keeps things modular so the notebook stays readable.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw HR dataset and do minimal type fixes."""
    df = pd.read_csv(path)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date columns to datetime; compute derived tenure features."""
    date_cols = ["DOB", "DateofHire", "DateofTermination", "LastPerformanceReview_Date"]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Reference date — last review date in the dataset acts as "today"
    ref_date = pd.Timestamp("2019-01-01")

    df["Age"] = ((ref_date - df["DOB"]).dt.days / 365.25).round(1)
    df["TenureYears"] = ((ref_date - df["DateofHire"]).dt.days / 365.25).round(2)
    df["DaysSinceLastReview"] = (ref_date - df["LastPerformanceReview_Date"]).dt.days

    # How long since termination (only relevant for termed employees)
    df["TerminationTenureYears"] = ((df["DateofTermination"] - df["DateofHire"]).dt.days / 365.25).round(2)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional predictive features from existing columns."""

    # Salary bands (quintile-based)
    df["SalaryBand"] = pd.qcut(df["Salary"], q=5, labels=["Q1","Q2","Q3","Q4","Q5"])

    # Late arrival risk flag
    df["LateRiskFlag"] = (df["DaysLateLast30"] >= 3).astype(int)

    # Absence risk flag (above median)
    median_abs = df["Absences"].median()
    df["HighAbsences"] = (df["Absences"] > median_abs).astype(int)

    # Low engagement flag
    df["LowEngagement"] = (df["EngagementSurvey"] < df["EngagementSurvey"].quantile(0.33)).astype(int)

    # Performance numeric mapping
    perf_map = {"PIP": 1, "Needs Improvement": 2, "Fully Meets": 3, "Exceeds": 4}
    df["PerfScoreNum"] = df["PerformanceScore"].map(perf_map)

    # Diversity hire flag (already in data as binary)
    df["DiversityHire"] = df["FromDiversityJobFairID"]

    return df


def drop_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns that would leak information about attrition
    (e.g. DateofTermination, TermReason) or are purely administrative IDs.
    """
    leakage_cols = [
        "Employee_Name", "EmpID", "DateofTermination", "TermReason",
        "EmploymentStatus", "PositionID", "DeptID", "ManagerID",
        "DOB", "DateofHire", "LastPerformanceReview_Date",
        "Zip", "State",  # too granular / not generalizable
        "TerminationTenureYears",  # only defined for termed employees
    ]
    df = df.drop(columns=[c for c in leakage_cols if c in df.columns])
    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True,
                         encoders: dict = None) -> tuple:
    """
    Label-encode object columns. Returns (encoded_df, encoder_dict).
    Pass fit=False and an existing encoder_dict to transform new data.
    """
    if encoders is None:
        encoders = {}

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in cat_cols:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = le.transform(df[col].astype(str))

    return df, encoders


def prepare_modeling_data(df: pd.DataFrame, target: str = "Termd",
                           test_size: float = 0.2, random_state: int = 42):
    """
    Full pipeline: clean → engineer → encode → split → scale.
    Returns X_train, X_test, y_train, y_test, feature_names, scaler.
    """
    df = parse_dates(df.copy())
    df = engineer_features(df)
    df = drop_leakage_columns(df)
    df, encoders = encode_categoricals(df)

    # Drop rows still missing key features
    df = df.dropna(subset=["Age", "TenureYears", "PerfScoreNum"])

    X = df.drop(columns=[target])
    y = df[target]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    return (X_train_sc, X_test_sc, y_train, y_test,
            feature_names, scaler, encoders, X_train, X_test)


if __name__ == "__main__":
    df = load_raw_data("../data/HRDataset_v14.csv")
    print("Raw shape:", df.shape)
    (X_tr, X_te, y_tr, y_te, feats, scaler, enc, _, _) = prepare_modeling_data(df)
    print("Train size:", X_tr.shape, "| Test size:", X_te.shape)
    print("Attrition rate in train:", round(y_tr.mean() * 100, 1), "%")
    print("Features:", feats)
