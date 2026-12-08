"""Water Quality Potability Prediction - End-to-End Training & Evaluation Pipeline.

Follows the VOIS AICTE Batch 2 (2026-2027) Project Brief:
- Zero-leakage preprocessing (median imputation + scaling fit inside CV/train only)
- Exploratory Data Analysis & visualization
- Classification comparison: Logistic Regression, Decision Tree, Random Forest,
  Tuned Random Forest, Extra Trees, Gradient Boosting, and XGBoost
- Evaluation on held-out stratified test set (Accuracy, Precision, Recall, F1, ROC-AUC)
- Feature importance inspection & sample water reading prediction
- Persists trained pipelines and evaluation artifacts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "water_potability.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COL = "Potability"
RANDOM_STATE = 42


def configure_plotting() -> None:
    """Set consistent, clean matplotlib/seaborn aesthetics."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def load_and_inspect_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load dataset and compute EDA audit metrics."""
    df = pd.read_csv(csv_path)
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    class_counts = df[TARGET_COL].value_counts().sort_index()
    class_pct = (class_counts / len(df) * 100).round(2)
    duplicates = int(df.duplicated().sum())

    summary: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "duplicates": duplicates,
        "missing_counts": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "missing_pct": {k: float(v) for k, v in missing_pct.items() if v > 0},
        "class_counts": {int(k): int(v) for k, v in class_counts.items()},
        "class_pct": {int(k): float(v) for k, v in class_pct.items()},
        "describe": df.describe().round(3).to_dict(),
    }
    return df, summary


def generate_eda_charts(df: pd.DataFrame, outputs_dir: Path) -> None:
    """Create and save EDA visualizations to outputs_dir."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class balance & missing values
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Non-Potable (0)", "Potable (1)"]
    colors = ["#E05A47", "#2B8CBE"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="black", alpha=0.9)
    axes[0].set_title("Target Class Distribution (Potability)")
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_ylim(0, max(counts.values) * 1.18)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 35,
            f"{cnt} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    miss_pct = miss / len(df) * 100
    hbars = axes[1].barh(miss.index, miss_pct.values, color="#F29F05", edgecolor="black", alpha=0.9)
    axes[1].set_title("Missing Values by Column (%)")
    axes[1].set_xlabel("Missing Percentage (%)")
    axes[1].set_xlim(0, max(miss_pct.values) * 1.28)
    for bar, cnt, pct in zip(hbars, miss.values, miss_pct.values):
        axes[1].text(
            pct + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt} rows ({pct:.2f}%)",
            va="center",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(outputs_dir / "01_class_balance_and_missing.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Feature distributions by Potability
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes_flat = axes.ravel()
    for idx, col in enumerate(FEATURE_COLS):
        ax = axes_flat[idx]
        for pot_val, lbl, col_hex in [(0, "Non-Potable (0)", "#E05A47"), (1, "Potable (1)", "#2B8CBE")]:
            subset = df.loc[df[TARGET_COL] == pot_val, col].dropna()
            sns.kdeplot(subset, ax=ax, label=lbl, color=col_hex, fill=True, alpha=0.25, linewidth=1.8)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
    fig.suptitle("Water Quality Feature Distributions by Potability", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(outputs_dir / "02_feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=0.5,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Pearson r)")
    fig.tight_layout()
    fig.savefig(outputs_dir / "03_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Boxplots across Potability
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for idx, col in enumerate(FEATURE_COLS):
        ax = axes.ravel()[idx]
        sns.boxplot(
            data=df,
            x=TARGET_COL,
            y=col,
            hue=TARGET_COL,
            palette={0: "#E05A47", 1: "#2B8CBE"},
            legend=False,
            ax=ax,
            fliersize=2,
        )
        ax.set_title(f"{col} vs Potability")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
        ax.set_xlabel("")
    fig.suptitle("Water Measurements Across Potability Classes", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(outputs_dir / "04_potability_boxplots.png", bbox_inches="tight")
    plt.close(fig)


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create leak-free scikit-learn pipelines for baseline and ensemble classifiers."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Logistic Regression (Balanced)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=7, min_samples_leaf=10, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=250,
                        learning_rate=0.05,
                        max_depth=5,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[Pipeline, dict[str, Any]]:
    """Tune Random Forest inside a leak-free Pipeline using StratifiedKFold GridSearchCV."""
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    param_grid = {
        "clf__n_estimators": [200, 350],
        "clf__max_depth": [None, 12, 18],
        "clf__min_samples_leaf": [1, 3],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params


def evaluate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fit models, compute 5-fold CV F1 and held-out test metrics."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    details: dict[str, dict[str, Any]] = {}

    for name, pipe in models.items():
        # Cross-validated F1 on train set only
        cv_f1_scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            pipe.fit(X_tr, y_tr)
            cv_pred = pipe.predict(X_val)
            cv_f1_scores.append(f1_score(y_val, cv_pred, zero_division=0))

        # Fit on full training split and evaluate on held-out test split
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        rows.append(
            {
                "Model": name,
                "CV_F1_Mean": round(float(np.mean(cv_f1_scores)), 4),
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1_Score": round(float(f1), 4),
                "ROC_AUC": round(float(roc_auc), 4),
            }
        )
        details[name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": cm.tolist(),
            "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        }

    results_df = pd.DataFrame(rows).sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).reset_index(drop=True)
    return results_df, details


def generate_evaluation_charts(
    results_df: pd.DataFrame,
    details: dict[str, dict[str, Any]],
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_model_name: str,
    outputs_dir: Path,
) -> pd.DataFrame:
    """Save model comparison, ROC curves, confusion matrices, and feature importance charts."""
    # 5. Model Comparison + ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=axes[0], palette="viridis")
    axes[0].set_title("Model Performance Comparison (Held-Out Test Set)")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=28)
    axes[0].legend(loc="upper right", fontsize=8)

    for model_name in results_df["Model"]:
        y_prob = details[model_name]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = results_df.loc[results_df["Model"] == model_name, "ROC_AUC"].values[0]
        lw = 2.6 if model_name == best_model_name else 1.4
        axes[1].plot(fpr, tpr, linewidth=lw, label=f"{model_name} (AUC={auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline")
    axes[1].set_title("ROC Curves Across Models")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(outputs_dir / "05_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Confusion Matrices for core brief models + best model
    selected = []
    for candidate in ["Logistic Regression", "Decision Tree", "Random Forest", best_model_name]:
        if candidate in details and candidate not in selected:
            selected.append(candidate)

    fig, axes = plt.subplots(1, len(selected), figsize=(4.3 * len(selected), 4.0))
    if len(selected) == 1:
        axes = [axes]
    for ax, name in zip(axes, selected):
        cm = np.array(details[name]["cm"])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Non-Potable (0)", "Potable (1)"],
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        f1_val = results_df.loc[results_df["Model"] == name, "F1_Score"].values[0]
        ax.set_title(f"{name}\n(F1={f1_val:.3f})")
    fig.suptitle("Confusion Matrices on Held-Out Test Set (n=656)", fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(outputs_dir / "06_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Feature Importance (Random Forest MDI + Best Model Permutation Importance)
    rf_pipe = fitted_models.get("Random Forest", fitted_models[best_model_name])
    rf_clf = rf_pipe.named_steps["clf"]
    rf_imp = pd.Series(rf_clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

    best_pipe = fitted_models[best_model_name]
    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="f1", n_jobs=1
    )
    perm_imp = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rf_imp.plot(kind="barh", ax=axes[0], color="#2B8CBE", edgecolor="black")
    axes[0].set_title("Random Forest Impurity Feature Importance")
    axes[0].set_xlabel("Mean Decrease in Impurity")

    perm_colors = ["#2CA02C" if v > 0 else "#D62728" for v in perm_imp.values]
    perm_imp.plot(kind="barh", ax=axes[1], color=perm_colors, edgecolor="black")
    axes[1].set_title(f"Test-Set Permutation Importance ({best_model_name}, F1)")
    axes[1].set_xlabel("Mean F1 Drop When Shuffled")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.9)

    fig.tight_layout()
    fig.savefig(outputs_dir / "07_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    imp_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "RF_Impurity_Importance": [round(float(rf_clf.feature_importances_[i]), 4) for i in range(len(FEATURE_COLS))],
            "Best_Model_Permutation_F1": [round(float(perm.importances_mean[i]), 4) for i in range(len(FEATURE_COLS))],
        }
    ).sort_values(by="RF_Impurity_Importance", ascending=False).reset_index(drop=True)
    return imp_df


def run_sample_predictions(best_pipe: Pipeline) -> list[dict[str, Any]]:
    """Test representative potable-range and non-potable water readings."""
    samples = [
        {
            "name": "Balanced Municipal Water Sample",
            "reading": {
                "ph": 7.1,
                "Hardness": 185.0,
                "Solids": 19500.0,
                "Chloramines": 7.2,
                "Sulfate": 330.0,
                "Conductivity": 410.0,
                "Organic_carbon": 12.5,
                "Trihalomethanes": 65.0,
                "Turbidity": 3.2,
            },
        },
        {
            "name": "Acidic High-TDS / High-Turbidity Sample",
            "reading": {
                "ph": 3.8,
                "Hardness": 295.0,
                "Solids": 45000.0,
                "Chloramines": 10.8,
                "Sulfate": 455.0,
                "Conductivity": 690.0,
                "Organic_carbon": 22.0,
                "Trihalomethanes": 105.0,
                "Turbidity": 6.1,
            },
        },
    ]
    outputs = []
    for item in samples:
        sample_df = pd.DataFrame([item["reading"]], columns=FEATURE_COLS)
        pred = int(best_pipe.predict(sample_df)[0])
        prob = best_pipe.predict_proba(sample_df)[0]
        outputs.append(
            {
                "name": item["name"],
                "reading": item["reading"],
                "predicted_potability": pred,
                "label": "Potable (1)" if pred == 1 else "Non-Potable (0)",
                "prob_non_potable": round(float(prob[0]), 4),
                "prob_potable": round(float(prob[1]), 4),
            }
        )
    return outputs


def main() -> None:
    configure_plotting()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df, eda_summary = load_and_inspect_data(DATA_PATH)
    print("Generating EDA charts...", flush=True)
    generate_eda_charts(df, OUTPUTS_DIR)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = build_candidate_pipelines()
    print("Tuning Random Forest via 5-fold Stratified GridSearchCV...", flush=True)
    tuned_rf_pipe, tuned_rf_params = tune_random_forest(X_train, y_train)
    models["Random Forest (Tuned)"] = tuned_rf_pipe

    print("Evaluating all models...", flush=True)
    results_df, details = evaluate_models(models, X_train, y_train, X_test, y_test)
    best_model_name = str(results_df.iloc[0]["Model"])
    best_pipe = models[best_model_name]

    imp_df = generate_evaluation_charts(
        results_df, details, models, X_test, y_test, best_model_name, OUTPUTS_DIR
    )

    # Save key models
    joblib.dump(best_pipe, MODELS_DIR / "best_water_potability_model.joblib")
    joblib.dump(models["Logistic Regression"], MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(models["Decision Tree"], MODELS_DIR / "decision_tree.joblib")
    joblib.dump(models["Random Forest"], MODELS_DIR / "random_forest.joblib")

    sample_preds = run_sample_predictions(best_pipe)

    results_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
    imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    summary_payload = {
        "eda": eda_summary,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "tuned_rf_params": tuned_rf_params,
        "best_model": best_model_name,
        "model_metrics": results_df.to_dict(orient="records"),
        "confusion_matrices": {k: v["cm"] for k, v in details.items()},
        "feature_importance": imp_df.to_dict(orient="records"),
        "sample_predictions": sample_preds,
    }
    (OUTPUTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("=== EDA Summary ===")
    print(f"Dataset shape: {eda_summary['rows']} rows x {eda_summary['columns']} columns")
    print(f"Duplicates: {eda_summary['duplicates']}")
    print(f"Missing counts: {eda_summary['missing_counts']}")
    print(f"Class counts: {eda_summary['class_counts']} ({eda_summary['class_pct']}%)")
    print("\n=== Tuned Random Forest Best Params ===")
    print(tuned_rf_params)
    print("\n=== Model Comparison (Held-Out Test Set) ===")
    print(results_df.to_string(index=False))
    print(f"\nBest Model (by F1_Score & ROC_AUC): {best_model_name}")
    print("\n=== Feature Importance ===")
    print(imp_df.to_string(index=False))
    print("\n=== Sample Predictions ===")
    for sp in sample_preds:
        print(f"- {sp['name']}: {sp['label']} (P(Potable)={sp['prob_potable']:.2%})")


if __name__ == "__main__":
    main()
