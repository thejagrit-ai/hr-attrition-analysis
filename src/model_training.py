"""
model_training.py
-----------------
Trains multiple classifiers, evaluates them, picks the best one,
and saves it. Also generates all model-related plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    ConfusionMatrixDisplay
)
from sklearn.calibration import calibration_curve

BG = "#F8FAFC"
PALETTE = ["#2563EB", "#DC2626"]

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_models() -> dict:
    """Return a dictionary of candidate classifiers."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=42, class_weight="balanced"),
        "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
        "KNN":                 KNeighborsClassifier(n_neighbors=7),
        "SVM":                 SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    }


def cross_validate_all(models: dict, X_train, y_train, cv: int = 5) -> pd.DataFrame:
    """Run stratified CV for every model and return a summary DataFrame."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        f1   = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1").mean()
        roc  = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc").mean()
        prec = cross_val_score(model, X_train, y_train, cv=skf, scoring="precision").mean()
        rec  = cross_val_score(model, X_train, y_train, cv=skf, scoring="recall").mean()
        rows.append({"Model": name, "F1": round(f1,4), "ROC-AUC": round(roc,4),
                     "Precision": round(prec,4), "Recall": round(rec,4)})
        print(f"  {name}: F1={f1:.3f}  ROC-AUC={roc:.3f}")
    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)


def plot_model_comparison(cv_results: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cv_results))
    width = 0.2
    metrics = ["F1", "ROC-AUC", "Precision", "Recall"]
    colors = ["#2563EB", "#DC2626", "#059669", "#F59E0B"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, cv_results[metric], width, label=metric, color=color, edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(cv_results["Model"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — 5-Fold Cross Validation", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.axhline(0.7, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "07_model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def train_best_model(models: dict, cv_results: pd.DataFrame, X_train, y_train):
    best_name = cv_results.iloc[0]["Model"]
    print(f"\nBest model: {best_name}")
    model = models[best_name]
    model.fit(X_train, y_train)
    return model, best_name


def plot_roc_pr_curves(model, X_test, y_test, model_name: str, out_dir: str):
    y_prob = model.predict_proba(X_test)[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{model_name} — ROC & PR Curves", fontweight="bold")

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0,1],[0,1], "k--", lw=1, alpha=0.4)
    axes[0].fill_between(fpr, tpr, alpha=0.1, color="#2563EB")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    axes[1].plot(rec, prec, color="#DC2626", lw=2, label=f"AP = {ap:.3f}")
    axes[1].fill_between(rec, prec, alpha=0.1, color="#DC2626")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "08_roc_pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_confusion_matrix(model, X_test, y_test, out_dir: str):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Active", "Termed"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix (Test Set)", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "09_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_feature_importance(model, feature_names: list, out_dir: str, top_n: int = 15):
    """Works for tree-based models with feature_importances_."""
    if not hasattr(model, "feature_importances_"):
        print("  Feature importance not available for this model type — skipping.")
        return

    importances = model.feature_importances_
    fi = (pd.Series(importances, index=feature_names)
            .sort_values(ascending=False)
            .head(top_n))

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#2563EB" if i < 5 else "#93C5FD" for i in range(len(fi))]
    ax.barh(fi.index[::-1], fi.values[::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title(f"Top {top_n} Feature Importances", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "10_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def save_model_artifacts(model, scaler, encoders, out_dir: str = "../models"):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model,    os.path.join(out_dir, "best_model.pkl"))
    joblib.dump(scaler,   os.path.join(out_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(out_dir, "encoders.pkl"))
    print(f"  Model artifacts saved to {out_dir}/")


def full_evaluation_report(model, X_test, y_test, model_name: str) -> str:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, target_names=["Active", "Termed"])
    auc = roc_auc_score(y_test, y_prob)
    out = f"\n{'='*55}\n"
    out += f"  Best Model: {model_name}\n"
    out += f"  ROC-AUC on Test Set: {auc:.4f}\n"
    out += f"{'='*55}\n\n"
    out += report
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_preprocessing import load_raw_data, prepare_modeling_data

    df = load_raw_data("../data/HRDataset_v14.csv")
    X_tr, X_te, y_tr, y_te, feats, scaler, encoders, _, _ = prepare_modeling_data(df)

    models = build_models()
    print("Running cross-validation...")
    cv_res = cross_validate_all(models, X_tr, y_tr)
    print(cv_res.to_string(index=False))

    plot_model_comparison(cv_res, out_dir="../assets")

    best_model, best_name = train_best_model(models, cv_res, X_tr, y_tr)

    plot_roc_pr_curves(best_model, X_te, y_te, best_name, out_dir="../assets")
    plot_confusion_matrix(best_model, X_te, y_te, out_dir="../assets")
    plot_feature_importance(best_model, feats, out_dir="../assets")
    save_model_artifacts(best_model, scaler, encoders)

    print(full_evaluation_report(best_model, X_te, y_te, best_name))
