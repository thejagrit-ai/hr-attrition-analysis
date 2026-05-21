"""
risk_segmentation.py
--------------------
Segments the workforce into attrition risk tiers using the trained model,
then produces an executive-level risk dashboard chart.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import joblib
import sys
sys.path.insert(0, os.path.dirname(__file__))
from data_preprocessing import load_raw_data, prepare_modeling_data

BG = "#F8FAFC"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False})

RISK_COLORS = {"Low": "#059669", "Medium": "#F59E0B", "High": "#DC2626"}


def segment_workforce(model, scaler, X_raw: pd.DataFrame, feature_names: list,
                       original_df: pd.DataFrame) -> pd.DataFrame:
    """Attach probability scores and risk tiers to the original (non-scaled) feature df."""
    X_sc = scaler.transform(X_raw[feature_names])
    probs = model.predict_proba(X_sc)[:, 1]

    result = original_df.copy().reset_index(drop=True)
    result = result.loc[X_raw.index].reset_index(drop=True)
    result["AttritionProbability"] = probs
    result["RiskTier"] = pd.cut(
        probs,
        bins=[0, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"]
    )
    return result


def plot_risk_dashboard(segmented: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("HR Attrition Risk Dashboard", fontsize=17, fontweight="bold", y=1.02)

    # 1. Risk tier distribution (donut)
    tier_counts = segmented["RiskTier"].value_counts().reindex(["Low", "Medium", "High"])
    ax = axes[0, 0]
    wedges, texts, autotexts = ax.pie(
        tier_counts.values, labels=tier_counts.index,
        autopct="%1.1f%%",
        colors=[RISK_COLORS[t] for t in tier_counts.index],
        pctdistance=0.82,
        wedgeprops={"width": 0.55, "edgecolor": "white", "linewidth": 3}
    )
    for at in autotexts:
        at.set_fontsize(11); at.set_fontweight("bold")
    ax.set_title("Workforce Risk Distribution", fontweight="bold")

    # 2. Risk by department
    ax = axes[0, 1]
    dept_risk = (segmented.groupby("Department")["AttritionProbability"]
                           .mean()
                           .sort_values(ascending=True))
    colors = [RISK_COLORS["High"] if v > 0.5 else
              RISK_COLORS["Medium"] if v > 0.3 else
              RISK_COLORS["Low"] for v in dept_risk.values]
    bars = ax.barh(dept_risk.index, dept_risk.values, color=colors, edgecolor="white")
    ax.set_xlabel("Avg Attrition Probability")
    ax.set_title("Average Risk by Department", fontweight="bold")
    ax.axvline(0.35, color="gray", linestyle="--", lw=1, alpha=0.6)
    for bar, val in zip(bars, dept_risk.values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}", va="center", fontsize=9)

    # 3. Probability distribution histogram
    ax = axes[1, 0]
    ax.hist(segmented["AttritionProbability"], bins=30, color="#2563EB",
            edgecolor="white", alpha=0.85)
    ax.axvline(0.35, color=RISK_COLORS["Medium"], linestyle="--", lw=1.5, label="Medium threshold")
    ax.axvline(0.65, color=RISK_COLORS["High"], linestyle="--", lw=1.5, label="High threshold")
    ax.set_xlabel("Predicted Attrition Probability")
    ax.set_ylabel("Employee Count")
    ax.set_title("Attrition Probability Distribution", fontweight="bold")
    ax.legend(fontsize=9)

    # 4. Risk tier by salary quartile
    ax = axes[1, 1]
    segmented["SalaryBand_raw"] = pd.qcut(segmented["Salary"], q=4,
                                           labels=["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"])
    pivot = (segmented.groupby(["SalaryBand_raw", "RiskTier"], observed=True)
                      .size()
                      .unstack(fill_value=0)
                      .reindex(columns=["Low","Medium","High"], fill_value=0))
    pivot.plot(kind="bar", stacked=True,
               color=[RISK_COLORS["Low"], RISK_COLORS["Medium"], RISK_COLORS["High"]],
               edgecolor="white", ax=ax, legend=True)
    ax.set_xlabel("Salary Band")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Risk Tier by Salary Band", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Risk", fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, "11_risk_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
    return path


if __name__ == "__main__":
    df = load_raw_data("../data/HRDataset_v14.csv")
    X_tr, X_te, y_tr, y_te, feats, scaler, encoders, X_tr_raw, X_te_raw = prepare_modeling_data(df)

    model  = joblib.load("../models/best_model.pkl")
    scaler = joblib.load("../models/scaler.pkl")

    # Combine train+test raw for full workforce view
    X_all_raw = pd.concat([X_tr_raw, X_te_raw])

    from data_preprocessing import parse_dates, engineer_features
    df_full = parse_dates(df.copy())
    df_full = engineer_features(df_full)

    segmented = segment_workforce(model, scaler, X_all_raw, feats, df_full)
    plot_risk_dashboard(segmented, out_dir="../assets")

    print("\nTop 10 High-Risk Employees (by probability):")
    high_risk = (segmented[segmented["RiskTier"] == "High"]
                 [["Employee_Name","Department","Salary","AttritionProbability"]]
                 .sort_values("AttritionProbability", ascending=False)
                 .head(10))
    print(high_risk.to_string(index=False))
