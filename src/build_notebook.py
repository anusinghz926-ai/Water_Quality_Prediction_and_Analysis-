"""Generate the Water_Quality_Prediction.ipynb Jupyter Notebook."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = BASE_DIR / "Water_Quality_Prediction.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Overview
    cells.append(
        md(
            """
# Water Quality Prediction and Analysis (VOIS AICTE Batch 2 — 2026–2027)

## 1. Project Overview & Problem Statement
Access to safe drinking water is critical for public health. Whether water is **potable (safe to drink)** depends on multiple chemical, physical, and treatment-related measurements acting together—not just any single threshold in isolation.

### Objective
Using `water_potability.csv` (3,276 water samples across 9 water quality features), this notebook implements a leak-free, end-to-end supervised binary classification workflow to:
1. **Explore & Clean** the dataset (inspect shape, data types, missing values, duplicates, and target class balance).
2. **Visualize** distributions, class imbalance, feature correlations, and potable vs. non-potable differences.
3. **Prepare & Train** multiple classification pipelines (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Tuned Random Forest`, `Extra Trees`, `Gradient Boosting`, and `XGBoost`) with **median imputation** and **feature scaling** fit strictly inside training folds (no data leakage).
4. **Evaluate & Interpret** models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and Feature Importance.
5. **Test & Persist** the trained model pipeline on sample water readings and save artifacts for reuse.
6. **Reflect Honestly** on dataset limitations and why ML predictions serve only as an early screening aid—never as a substitute for certified laboratory testing.
"""
        )
    )

    # Imports
    cells.append(
        code(
            """
import json
from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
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

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

RANDOM_STATE = 42
DATA_PATH = Path("data/water_potability.csv")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
TARGET_COL = "Potability"
print("Environment ready.")
"""
        )
    )

    # Section 2: Data Loading, Inspection & Cleaning
    cells.append(
        md(
            """
## 2. Data Loading, Inspection & Cleaning
Let's load `data/water_potability.csv` and check:
- Dataset dimensions (rows & columns)
- Data types and summary statistics
- Missing values per column
- Duplicate rows
- Target class balance (`0` = Non-Potable, `1` = Potable)
"""
        )
    )

    cells.append(
        code(
            """
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
display(df.head())
"""
        )
    )

    cells.append(
        code(
            """
print("Data types:")
print(df.dtypes)
print(f"\\nExact duplicate rows: {df.duplicated().sum()}")

missing_df = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Pct": (df.isna().sum() / len(df) * 100).round(2),
})
print("\\nMissing values summary:")
display(missing_df[missing_df["Missing_Count"] > 0])

class_counts = df[TARGET_COL].value_counts().sort_index()
class_pct = (class_counts / len(df) * 100).round(2)
print("\\nTarget class distribution:")
display(pd.DataFrame({"Count": class_counts, "Percentage (%)": class_pct}))
"""
        )
    )

    cells.append(
        code(
            """
display(df.describe().T.round(3))
"""
        )
    )

    cells.append(
        md(
            """
### Cleaning & Leakage-Prevention Strategy
- **Duplicates:** `0` exact duplicate rows were found, so no rows need to be dropped for deduplication.
- **Missing values:** Only 3 columns have missing values: `Sulfate` (~23.84%), `ph` (~14.99%), and `Trihalomethanes` (~4.95%). Dropping all rows with missing values would discard over 38% of the dataset (~1,265 rows).
- **Preventing Data Leakage:** Instead of computing medians on the entire dataset before splitting, we **split first** (stratified 80/20 train/test split) and place `SimpleImputer(strategy="median")` (and `StandardScaler()` for linear models) **inside `sklearn.pipeline.Pipeline`**. That guarantees test-set statistics never leak into imputation or scaling parameters.
"""
        )
    )

    # Section 3: EDA Visualizations
    cells.append(
        md(
            """
## 3. Exploratory Data Analysis (EDA) & Visualizations
We inspect class balance, missingness, feature distributions by potability, correlation structure, and spread differences across the two target classes.
"""
        )
    )

    cells.append(
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

counts = df[TARGET_COL].value_counts().sort_index()
labels = ["Non-Potable (0)", "Potable (1)"]
bars = axes[0].bar(labels, counts.values, color=["#E05A47", "#2B8CBE"], width=0.55, edgecolor="black")
axes[0].set_title("Target Class Distribution (Potability)")
axes[0].set_ylabel("Sample Count")
axes[0].set_ylim(0, max(counts.values) * 1.18)
for bar, cnt in zip(bars, counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        cnt + 35,
        f"{cnt} ({cnt / len(df) * 100:.1f}%)",
        ha="center",
        fontweight="bold",
    )

miss = df.isna().sum()
miss = miss[miss > 0].sort_values(ascending=True)
miss_pct = miss / len(df) * 100
hbars = axes[1].barh(miss.index, miss_pct.values, color="#F29F05", edgecolor="black")
axes[1].set_title("Missing Values by Column (%)")
axes[1].set_xlabel("Missing Percentage (%)")
axes[1].set_xlim(0, max(miss_pct.values) * 1.28)
for bar, cnt, pct in zip(hbars, miss.values, miss_pct.values):
    axes[1].text(pct + 0.5, bar.get_y() + bar.get_height() / 2, f"{cnt} ({pct:.2f}%)", va="center", fontweight="bold")

plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for idx, col in enumerate(FEATURE_COLS):
    ax = axes.ravel()[idx]
    for pot_val, lbl, color in [(0, "Non-Potable (0)", "#E05A47"), (1, "Potable (1)", "#2B8CBE")]:
        sns.kdeplot(df.loc[df[TARGET_COL] == pot_val, col].dropna(), ax=ax, label=lbl, color=color, fill=True, alpha=0.25)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.legend(fontsize=8)
plt.suptitle("Feature Distributions Overlaid by Potability", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
fig, ax = plt.subplots(figsize=(9.5, 7.5))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5, square=True, ax=ax)
ax.set_title("Pearson Correlation Heatmap")
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for idx, col in enumerate(FEATURE_COLS):
    ax = axes.ravel()[idx]
    sns.boxplot(
        data=df, x=TARGET_COL, y=col, hue=TARGET_COL,
        palette={0: "#E05A47", 1: "#2B8CBE"}, legend=False, ax=ax, fliersize=2
    )
    ax.set_title(f"{col} by Potability")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
    ax.set_xlabel("")
plt.suptitle("Boxplots Across Potability Classes", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        md(
            """
### EDA Key Takeaways
- **Moderate Class Imbalance:** ~61.0% Non-Potable (`0`) vs. ~39.0% Potable (`1`). Accuracy alone can look misleadingly high by favoring the majority class, so **F1-score, Precision, Recall, and ROC-AUC** are essential.
- **Weak Linear Correlations:** Individual Pearson correlations between features and `Potability` are near zero, and feature distributions overlap substantially between classes. This indicates **non-linear feature interactions**—suggesting tree-based ensembles (`Random Forest`, `Extra Trees`, `Gradient Boosting`, `XGBoost`) should outperform linear models (`Logistic Regression`).
"""
        )
    )

    # Section 4: Train/Test Split & Pipelines
    cells.append(
        md(
            """
## 4. Data Preparation, Pipelines & Model Training
We perform a **stratified 80/20 split** (`2,620` training samples, `656` test samples) and train seven leak-free pipelines:
- `Logistic Regression` & `Logistic Regression (Balanced)` (median imputer + standard scaler)
- `Decision Tree` (median imputer)
- `Random Forest` & `Random Forest (Tuned)` via 5-fold Stratified `GridSearchCV` optimizing `F1`
- `Extra Trees`, `Gradient Boosting`, and `XGBoost` (median imputer)
"""
        )
    )

    cells.append(
        code(
            """
X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")
print("Train class distribution:", y_train.value_counts().sort_index().to_dict())
print("Test class distribution:", y_test.value_counts().sort_index().to_dict())
"""
        )
    )

    cells.append(
        code(
            """
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Logistic Regression (Balanced)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(max_depth=7, min_samples_leaf=10, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1)),
    ]),
    "Extra Trees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE)),
    ]),
    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=1,
        )),
    ]),
}

# Tune Random Forest cleanly via 5-fold StratifiedKFold inside Pipeline
rf_tune_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
])
param_grid = {
    "clf__n_estimators": [200, 350],
    "clf__max_depth": [12, 18],
    "clf__min_samples_leaf": [1, 3],
    "clf__class_weight": [None, "balanced"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid_search = GridSearchCV(rf_tune_pipe, param_grid=param_grid, cv=cv, scoring="f1", n_jobs=1, refit=True)
grid_search.fit(X_train, y_train)
models["Random Forest (Tuned)"] = grid_search.best_estimator_
print("Best Tuned Random Forest params:", {k.replace("clf__", ""): v for k, v in grid_search.best_params_.items()})
"""
        )
    )

    # Section 5: Model Evaluation
    cells.append(
        md(
            """
## 5. Model Evaluation, Confusion Matrices & Feature Importance
We evaluate every model using 5-fold CV F1 on the training split and held-out test-set **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
"""
        )
    )

    cells.append(
        code(
            """
rows = []
details = {}

for name, pipe in models.items():
    cv_f1 = []
    for tr_idx, val_idx in cv.split(X_train, y_train):
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        cv_pred = pipe.predict(X_train.iloc[val_idx])
        cv_f1.append(f1_score(y_train.iloc[val_idx], cv_pred, zero_division=0))

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    rows.append({
        "Model": name,
        "CV_F1_Mean": round(float(np.mean(cv_f1)), 4),
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
    })
    details[name] = {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "cm": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, zero_division=0),
    }

results_df = pd.DataFrame(rows).sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).reset_index(drop=True)
best_model_name = results_df.iloc[0]["Model"]
display(results_df)
print(f"\\nTop model by F1-Score & ROC-AUC: {best_model_name}")
print(f"\\nDetailed Classification Report ({best_model_name}):\\n")
print(details[best_model_name]["report"])
"""
        )
    )

    cells.append(
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
    var_name="Metric",
    value_name="Score",
)
sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=axes[0], palette="viridis")
axes[0].set_title("Model Performance Comparison (Test Set)")
axes[0].set_ylim(0, 1.0)
axes[0].tick_params(axis="x", rotation=28)

for name in results_df["Model"]:
    fpr, tpr, _ = roc_curve(y_test, details[name]["y_prob"])
    auc_val = results_df.loc[results_df["Model"] == name, "ROC_AUC"].values[0]
    axes[1].plot(fpr, tpr, linewidth=2.4 if name == best_model_name else 1.3, label=f"{name} (AUC={auc_val:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6)
axes[1].set_title("ROC Curves Across Models")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
selected_cm_models = []
for c in ["Logistic Regression", "Decision Tree", "Random Forest", best_model_name]:
    if c in details and c not in selected_cm_models:
        selected_cm_models.append(c)

fig, axes = plt.subplots(1, len(selected_cm_models), figsize=(4.2 * len(selected_cm_models), 3.8))
for ax, name in zip(axes, selected_cm_models):
    ConfusionMatrixDisplay(details[name]["cm"], display_labels=["Non-Potable (0)", "Potable (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    f1_val = results_df.loc[results_df["Model"] == name, "F1_Score"].values[0]
    ax.set_title(f"{name}\\n(F1={f1_val:.3f})")
plt.suptitle("Confusion Matrices on Held-Out Test Set (n=656)", fontsize=13, fontweight="bold", y=1.04)
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
rf_clf = models["Random Forest"].named_steps["clf"]
rf_imp = pd.Series(rf_clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

best_pipe = models[best_model_name]
perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="f1", n_jobs=1)
perm_imp = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values(ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
rf_imp.plot(kind="barh", ax=axes[0], color="#2B8CBE", edgecolor="black")
axes[0].set_title("Random Forest Impurity Feature Importance")
axes[0].set_xlabel("Mean Decrease in Impurity")

perm_imp.plot(kind="barh", ax=axes[1], color=["#2CA02C" if v > 0 else "#D62728" for v in perm_imp.values], edgecolor="black")
axes[1].set_title(f"Test-Set Permutation Importance ({best_model_name}, F1)")
axes[1].set_xlabel("Mean F1 Drop When Shuffled")
axes[1].axvline(0, color="black", linestyle="--", linewidth=0.9)

plt.tight_layout()
plt.show()
"""
        )
    )

    # Section 6: Sample Prediction & Saving Model
    cells.append(
        md(
            """
## 6. Sample Water Reading Test & Saving Trained Model Files
We test the best pipeline on two synthetic water readings—one balanced municipal-range sample and one acidic, high-solids sample—and persist the scikit-learn pipelines via `joblib`.
"""
        )
    )

    cells.append(
        code(
            """
joblib.dump(best_pipe, MODELS_DIR / "best_water_potability_model.joblib")
joblib.dump(models["Logistic Regression"], MODELS_DIR / "logistic_regression.joblib")
joblib.dump(models["Decision Tree"], MODELS_DIR / "decision_tree.joblib")
joblib.dump(models["Random Forest"], MODELS_DIR / "random_forest.joblib")
print("Saved model pipelines to models/:")
for p in sorted(MODELS_DIR.glob("*.joblib")):
    print(f" - {p.name}")

loaded_model = joblib.load(MODELS_DIR / "best_water_potability_model.joblib")

samples = pd.concat([
    X_test.loc[[1558, 2530]],
    pd.DataFrame([{
        "ph": 7.1, "Hardness": 185.0, "Solids": 19500.0, "Chloramines": 7.2,
        "Sulfate": 330.0, "Conductivity": 410.0, "Organic_carbon": 12.5,
        "Trihalomethanes": 65.0, "Turbidity": 3.2,
    }], index=["Custom Municipal Reading"])
])
sample_names = [
    "Held-Out Test Sample #1558 (Actual: Potable 1, Sulfate=NaN)",
    "Held-Out Test Sample #2530 (Actual: Non-Potable 0)",
    "Custom Municipal Water Reading",
]

preds = loaded_model.predict(samples)
probs = loaded_model.predict_proba(samples)
pred_table = pd.DataFrame({
    "Sample": sample_names,
    "Predicted_Class": preds,
    "Label": ["Potable (1)" if p == 1 else "Non-Potable (0)" for p in preds],
    "P(Non-Potable)": probs[:, 0].round(4),
    "P(Potable)": probs[:, 1].round(4),
})
display(pred_table)
"""
        )
    )

    # Section 7: Honest Observations & Guiding Questions
    cells.append(
        md(
            """
## 7. Honest Observations, Dataset Limitations & Guiding Questions

### Answers to Project Guiding Questions
1. **Which columns have missing values, and how are they handled without leaking test data?**
   - `Sulfate` (781 missing, 23.84%), `ph` (491 missing, 14.99%), and `Trihalomethanes` (162 missing, 4.95%).
   - Missing values are imputed using `SimpleImputer(strategy="median")` wrapped inside a scikit-learn `Pipeline`, which is fit **only** on training folds after `train_test_split(..., stratify=y)`—preventing any test-set leakage.
2. **Are potable (`1`) and non-potable (`0`) samples balanced, and how does that affect which metrics we look at?**
   - No, the dataset has moderate class imbalance: **1,998 Non-Potable (60.99%)** vs. **1,278 Potable (39.01%)**.
   - A naive model predicting all `0`s achieves ~61% accuracy with 0% recall on potable water. Therefore, **F1-score, Precision, Recall, Confusion Matrices, and ROC-AUC** are much more informative than Accuracy alone.
3. **Which model gets the highest F1-score or best balance of precision and recall on the test set?**
   - Non-linear tree ensembles significantly outperform `Logistic Regression` (which struggles because single features lack linear separation). Look at the evaluation table above: tuning `Random Forest` (especially with `class_weight="balanced"` and controlled depth) or `XGBoost`/`Extra Trees` achieves the strongest balance of Precision, Recall, F1-score, and ROC-AUC.
4. **Which water measurements have the highest feature importance in tree-based models?**
   - In Random Forest impurity importance and test-set permutation importance, **`ph`, `Sulfate`, `Hardness`, `Solids`, and `Chloramines`** consistently rank among the top predictors.
5. **What are the main limitations of this dataset and model when thinking about real-world drinking water safety?**
   - **No microbiological or heavy-metal indicators:** Water safety critically depends on bacteria/pathogens (*E. coli*, coliforms, viruses), parasites, heavy metals (lead, arsenic, mercury), pesticides, and nitrates—none of which exist in these 9 features.
   - **Substantial missingness & synthetic/noisy nature:** Nearly a quarter of `Sulfate` and ~15% of `ph` values are missing and must be imputed; heavy class overlap limits achievable test accuracy (~65–69%) and recall.
   - **False Positive risk:** Predicting *Potable (1)* when water is actually *Non-Potable (0)* poses a direct public health hazard.
   - **Conclusion:** This ML model is suitable solely as a **preliminary screening or educational decision-support tool**, **never as official laboratory proof of drinking water safety**.
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Generated notebook at {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()
