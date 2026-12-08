# Water Quality Prediction and Analysis (VOIS AICTE Batch 2, 2026–2027)

An end-to-end supervised Machine Learning project predicting drinking water potability (`0` = Non-Potable, `1` = Potable) from 9 physicochemical water quality measurements (`water_potability.csv`), following the **VOIS AICTE Major Project** guidelines.

## Project Structure

```text
water-quality-prediction/
├── data/
│   └── water_potability.csv                              # 3,276 samples x 10 columns
├── models/
│   ├── best_water_potability_model.joblib                # Tuned Random Forest Pipeline
│   ├── random_forest.joblib
│   ├── decision_tree.joblib
│   └── logistic_regression.joblib
├── outputs/
│   ├── 01_class_balance_and_missing.png                  # Target distribution & missingness
│   ├── 02_feature_distributions.png                      # KDE distributions by Potability
│   ├── 03_correlation_heatmap.png                        # Pearson correlation matrix
│   ├── 04_potability_boxplots.png                        # Feature boxplots by class
│   ├── 05_model_comparison.png                           # Metrics bar chart & ROC curves
│   ├── 06_confusion_matrices.png                         # Held-out test confusion matrices
│   ├── 07_feature_importance.png                         # RF Impurity & Permutation Importance
│   ├── model_comparison.csv                              # Metrics table (8 models)
│   ├── feature_importance.csv                            # Feature importance scores
│   └── metrics_summary.json                              # Full structured run summary
├── src/
│   ├── train_and_evaluate.py                             # Reproducible training & evaluation script
│   ├── predict.py                                        # CLI inference script using saved pipeline
│   ├── build_notebook.py                                 # Generates Water_Quality_Prediction.ipynb
│   └── build_ppt.py                                      # Populates VOIS PPTX submission deck
├── Water_Quality_Prediction.ipynb                        # Executed, documented Jupyter Notebook
├── VOIS_Major_Project_Water_Quality_Prediction.pptx      # Filled VOIS submission presentation
├── VOIS_Major_Project_PPT_Submission_Template.pptx       # Original template
├── Major_Project_WaterQualityPrediction.docx             # Original project brief
├── requirements.txt
└── README.md
```

## Dataset Audit & Preprocessing

- **Rows & Columns:** `3,276` samples × `10` columns (`9` features + `Potability`)
- **Duplicates:** `0` exact duplicate rows
- **Missing Values:**
  - `Sulfate`: `781` (`23.84%`)
  - `ph`: `491` (`14.99%`)
  - `Trihalomethanes`: `162` (`4.95%`)
- **Class Imbalance:** `1,998` Non-Potable (`60.99%`) vs. `1,278` Potable (`39.01%`)
- **Zero Data Leakage:** Stratified 80/20 split (`2,620` train / `656` test) performed *before* preprocessing; `SimpleImputer(strategy="median")` and `StandardScaler()` (for linear models) are encapsulated inside `sklearn.pipeline.Pipeline`.

## Held-Out Test Set Results (`n = 656`)

| Model | CV F1 (Mean) | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest (Tuned)** | **0.5524** | 0.6524 | 0.5660 | **0.4688** | **0.5128** | **0.6662** |
| XGBoost | 0.4610 | 0.6707 | 0.6250 | 0.3906 | 0.4808 | 0.6588 |
| Logistic Regression (Balanced) | 0.4155 | 0.5244 | 0.4146 | 0.5312 | 0.4658 | 0.5474 |
| Random Forest | 0.4575 | 0.6631 | 0.6378 | 0.3164 | 0.4230 | 0.6566 |
| Extra Trees | 0.4216 | **0.6723** | **0.7030** | 0.2773 | 0.3978 | 0.6549 |
| Gradient Boosting | 0.4028 | 0.6601 | 0.6514 | 0.2773 | 0.3890 | 0.6605 |
| Decision Tree | 0.3303 | 0.6357 | 0.5794 | 0.2422 | 0.3416 | 0.5886 |
| Logistic Regression | 0.0000 | 0.6098 | 0.0000 | 0.0000 | 0.0000 | 0.5481 |

- **Top Features (Random Forest & Permutation Importance):** `ph`, `Sulfate`, `Hardness`, `Solids`, and `Chloramines`.

## How to Run

1. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Run the training & evaluation pipeline:**
   ```powershell
   python src\train_and_evaluate.py
   ```
3. **Run sample prediction via CLI:**
   ```powershell
   python src\predict.py --ph 7.1 --hardness 185 --solids 19500 --chloramines 7.2 --sulfate 330 --conductivity 410 --organic-carbon 12.5 --trihalomethanes 65 --turbidity 3.2
   ```
4. **Open the executed Jupyter Notebook:**
   Open `Water_Quality_Prediction.ipynb` in JupyterLab / VS Code.

## Honest Observations & Safety Disclaimer

- **Why predictions are NOT laboratory proof:** `water_potability.csv` measures only 9 physicochemical parameters and omits biological pathogens (*E. coli*, coliforms, viruses), heavy metals (lead, arsenic, mercury), pesticides, and nitrates.
- **Data limitations:** High missingness in `Sulfate` (23.84%) and `ph` (14.99%) plus heavy class overlap limit overall separability (`ROC-AUC ≈ 0.666`). Any False Positive (`Non-Potable` water predicted as `Potable`) is a safety risk, so this model must only be used as an **early screening aid alongside certified laboratory testing**.

## VOIS Submission Checklist

Before submitting `VOIS_Major_Project_Water_Quality_Prediction.pptx`, fill in your personal details on:
- **Slide 1:** Your Name, College Name, and AICTE STU ID
- **Slide 12:** Your GitHub Repository URL
- **Slide 13:** Screenshot of your VOIS *Introduction to Machine Learning* Course Completion Certificate
