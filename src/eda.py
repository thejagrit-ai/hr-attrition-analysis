"""
eda.py
------
Exploratory Data Analysis — generates and saves all EDA plots.
Run standalone or import generate_all_plots() from the notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# ── consistent style across all charts ──────────────────────────────────────
PALETTE = ["#2563EB", "#DC2626"]   # active=blue, termed=red
ACCENT  = "#F59E0B"
BG      = "#F8FAFC"

def _style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    })

_style()


def plot_attrition_overview(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Employee Attrition — Overview", fontsize=15, fontweight="bold", y=1.02)

    # Pie chart
    counts = df["Termd"].value_counts()
    labels = ["Active", "Termed"]
    axes[0].pie(counts, labels=labels, autopct="%1.1f%%",
                colors=PALETTE, startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title("Overall Attrition Split")

    # By department
    dept_attr = df.groupby("Department")["Termd"].mean().sort_values(ascending=True) * 100
    bars = axes[1].barh(dept_attr.index, dept_attr.values, color="#2563EB", edgecolor="white")
    axes[1].set_xlabel("Attrition Rate (%)")
    axes[1].set_title("Attrition Rate by Department")
    for bar, val in zip(bars, dept_attr.values):
        axes[1].text(val + 0.3, bar.get_y() + bar.get_height()/2,
                     f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, "01_attrition_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_salary_analysis(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Salary Distribution & Attrition", fontsize=15, fontweight="bold")

    # KDE by attrition
    for label, color in zip([0, 1], PALETTE):
        subset = df[df["Termd"] == label]["Salary"]
        axes[0].hist(subset, bins=25, alpha=0.6, color=color, label=["Active","Termed"][label], edgecolor="white")
    axes[0].set_xlabel("Salary ($)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Salary Distribution by Attrition Status")
    axes[0].legend()

    # Box plot per department
    dept_order = df.groupby("Department")["Salary"].median().sort_values().index
    df_plot = df.copy()
    df_plot["Termd_Label"] = df_plot["Termd"].map({0: "Active", 1: "Termed"})
    sns.boxplot(data=df_plot, x="Department", y="Salary", hue="Termd_Label",
                palette={"Active": PALETTE[0], "Termed": PALETTE[1]},
                order=dept_order, ax=axes[1])
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right")
    axes[1].set_title("Salary by Department & Attrition")
    axes[1].legend(title="Status")

    plt.tight_layout()
    path = os.path.join(out_dir, "02_salary_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_performance_engagement(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Performance & Engagement Deep Dive", fontsize=15, fontweight="bold")

    # Attrition rate per performance score
    perf_order = ["PIP", "Needs Improvement", "Fully Meets", "Exceeds"]
    perf_attr = (df.groupby("PerformanceScore")["Termd"]
                   .mean()
                   .reindex(perf_order) * 100)
    bars = axes[0].bar(perf_attr.index, perf_attr.values,
                       color=["#DC2626","#F59E0B","#2563EB","#059669"], edgecolor="white")
    axes[0].set_ylabel("Attrition Rate (%)")
    axes[0].set_title("Attrition Rate by Performance Score")
    axes[0].set_ylim(0, 100)
    for bar, val in zip(bars, perf_attr.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, val + 1,
                     f"{val:.0f}%", ha="center", fontsize=10, fontweight="bold")

    # Engagement survey vs satisfaction scatter
    df_plot = df.copy()
    df_plot["Termd_Label"] = df_plot["Termd"].map({0: "Active", 1: "Termed"})
    for label, color in zip(["Active","Termed"], PALETTE):
        sub = df_plot[df_plot["Termd_Label"] == label]
        axes[1].scatter(sub["EngagementSurvey"], sub["EmpSatisfaction"],
                        alpha=0.5, color=color, label=label, edgecolors="white", linewidth=0.5)
    axes[1].set_xlabel("Engagement Survey Score")
    axes[1].set_ylabel("Employee Satisfaction (1–5)")
    axes[1].set_title("Engagement vs Satisfaction")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "03_performance_engagement.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_recruitment_analysis(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Recruitment Source Analysis", fontsize=15, fontweight="bold")

    # Count per source
    src_counts = df["RecruitmentSource"].value_counts()
    axes[0].barh(src_counts.index, src_counts.values, color="#2563EB", edgecolor="white")
    axes[0].set_xlabel("Number of Hires")
    axes[0].set_title("Hires per Recruitment Source")

    # Attrition per source
    src_attr = (df.groupby("RecruitmentSource")["Termd"]
                  .mean()
                  .sort_values(ascending=False) * 100)
    colors = [PALETTE[1] if v > 35 else PALETTE[0] for v in src_attr.values]
    axes[1].barh(src_attr.index, src_attr.values, color=colors, edgecolor="white")
    axes[1].axvline(x=df["Termd"].mean()*100, color="gray", linestyle="--", linewidth=1, label="Avg Attrition")
    axes[1].set_xlabel("Attrition Rate (%)")
    axes[1].set_title("Attrition Rate by Recruitment Source")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, "04_recruitment_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_demographics(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Workforce Demographics & Attrition", fontsize=15, fontweight="bold")

    # Gender
    gender_attr = df.groupby("Sex")["Termd"].mean() * 100
    axes[0].bar(gender_attr.index, gender_attr.values, color=["#2563EB","#7C3AED"], edgecolor="white")
    axes[0].set_ylabel("Attrition Rate (%)")
    axes[0].set_title("Attrition by Gender")
    axes[0].set_ylim(0, 60)

    # Marital status
    marital_attr = df.groupby("MaritalDesc")["Termd"].mean().sort_values(ascending=False) * 100
    axes[1].bar(marital_attr.index, marital_attr.values, color="#0891B2", edgecolor="white")
    axes[1].set_xticklabels(marital_attr.index, rotation=25, ha="right")
    axes[1].set_ylabel("Attrition Rate (%)")
    axes[1].set_title("Attrition by Marital Status")

    # Race description
    race_attr = df.groupby("RaceDesc")["Termd"].mean().sort_values(ascending=True) * 100
    axes[2].barh(race_attr.index, race_attr.values, color="#059669", edgecolor="white")
    axes[2].set_xlabel("Attrition Rate (%)")
    axes[2].set_title("Attrition by Race/Ethnicity")

    plt.tight_layout()
    path = os.path.join(out_dir, "05_demographics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str):
    num_cols = ["Salary", "EngagementSurvey", "EmpSatisfaction",
                "SpecialProjectsCount", "DaysLateLast30", "Absences", "Termd"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "06_correlation_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def generate_all_plots(df: pd.DataFrame, out_dir: str = "../assets"):
    os.makedirs(out_dir, exist_ok=True)
    print("Generating EDA plots...")
    plot_attrition_overview(df, out_dir)
    plot_salary_analysis(df, out_dir)
    plot_performance_engagement(df, out_dir)
    plot_recruitment_analysis(df, out_dir)
    plot_demographics(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    print("All EDA plots saved.")


if __name__ == "__main__":
    df = pd.read_csv("../data/HRDataset_v14.csv")
    generate_all_plots(df, out_dir="../assets")
