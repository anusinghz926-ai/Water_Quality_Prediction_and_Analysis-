"""Populate VOIS_Major_Project_PPT_Submission_Template.pptx with verified results.

Generates:
1. Clean dark-theme code snippet images (via Pillow/matplotlib) for the Results slides.
2. VOIS_Major_Project_Water_Quality_Prediction.pptx preserving the VOIS template layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = BASE_DIR / "VOIS_Major_Project_PPT_Submission_Template.pptx"
OUTPUT_PPTX_PATH = BASE_DIR / "VOIS_Major_Project_Water_Quality_Prediction.pptx"
OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics_summary.json"

DARK_SLATE = RGBColor(0x2C, 0x3C, 0x43)
TEAL_BLUE = RGBColor(0x2E, 0x83, 0xC3)
MUTED_GRAY = RGBColor(0x5A, 0x67, 0x72)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BG = RGBColor(0xF3, 0xF7, 0xFA)


def render_code_card(title: str, code_lines: list[str], out_path: Path) -> None:
    """Render a crisp dark-editor code snippet PNG for PPT result slides."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=180)
    fig.patch.set_facecolor("#1E242B")
    ax.set_facecolor("#1E242B")
    ax.axis("off")

    # Header bar
    ax.text(
        0.02, 0.95, f"● ● ●   {title}",
        transform=ax.transAxes,
        color="#8AB4F8",
        fontsize=10.5,
        fontweight="bold",
        fontfamily="DejaVu Sans Mono",
        va="top",
    )
    body = "\n".join(code_lines)
    ax.text(
        0.02, 0.86, body,
        transform=ax.transAxes,
        color="#E6EDF3",
        fontsize=8.3,
        fontfamily="DejaVu Sans Mono",
        va="top",
        linespacing=1.35,
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def generate_code_cards(metrics: dict) -> None:
    """Create code screenshot cards reflecting the exact executed pipeline."""
    eda = metrics["eda"]
    best_params = metrics["tuned_rf_params"]
    best_model = metrics["best_model"]
    sample_preds = metrics["sample_predictions"]

    render_code_card(
        "1_explore_and_clean.py",
        [
            "df = pd.read_csv('data/water_potability.csv')",
            f"print(df.shape)  # -> ({eda['rows']}, {eda['columns']})",
            f"print('Duplicates:', df.duplicated().sum())  # -> {eda['duplicates']}",
            "",
            "# Missing values check",
            "print(df.isna().sum()[df.isna().sum() > 0])",
            f"# ph: {eda['missing_counts']['ph']} ({eda['missing_pct']['ph']}%)",
            f"# Sulfate: {eda['missing_counts']['Sulfate']} ({eda['missing_pct']['Sulfate']}%)",
            f"# Trihalomethanes: {eda['missing_counts']['Trihalomethanes']} ({eda['missing_pct']['Trihalomethanes']}%)",
            "",
            "# Class balance (0=Non-Potable, 1=Potable)",
            "print(df['Potability'].value_counts())",
            f"# 0: {eda['class_counts']['0']} ({eda['class_pct']['0']}%) | 1: {eda['class_counts']['1']} ({eda['class_pct']['1']}%)",
        ],
        OUTPUTS_DIR / "code_shot_1_eda.png",
    )

    render_code_card(
        "2_leak_free_pipelines.py",
        [
            "X_train, X_test, y_train, y_test = train_test_split(",
            "    X, y, test_size=0.20, stratify=y, random_state=42",
            ")  # 2620 train / 656 test rows",
            "",
            "lr_pipe = Pipeline([",
            "    ('imputer', SimpleImputer(strategy='median')),",
            "    ('scaler', StandardScaler()),",
            "    ('clf', LogisticRegression(max_iter=1000)),",
            "])",
            "rf_pipe = Pipeline([",
            "    ('imputer', SimpleImputer(strategy='median')),",
            "    ('clf', RandomForestClassifier(random_state=42)),",
            "])",
            "search = GridSearchCV(rf_pipe, param_grid, cv=5, scoring='f1')",
            f"# Best RF Params: {best_params}",
            f"# Top Test Model: {best_model}",
        ],
        OUTPUTS_DIR / "code_shot_2_models.png",
    )

    sp0 = sample_preds[0]
    render_code_card(
        "3_save_and_predict.py",
        [
            "joblib.dump(best_pipe, 'models/best_water_potability_model.joblib')",
            "model = joblib.load('models/best_water_potability_model.joblib')",
            "",
            "sample = pd.DataFrame([{",
            "    'ph': 7.1, 'Hardness': 185.0, 'Solids': 19500.0,",
            "    'Chloramines': 7.2, 'Sulfate': 330.0,",
            "    'Conductivity': 410.0, 'Organic_carbon': 12.5,",
            "    'Trihalomethanes': 65.0, 'Turbidity': 3.2",
            "}])",
            "pred = model.predict(sample)[0]",
            "prob = model.predict_proba(sample)[0]",
            f"# Output -> {sp0['label']}",
            f"# P(Non-Potable)={sp0['prob_non_potable']:.4f}, P(Potable)={sp0['prob_potable']:.4f}",
        ],
        OUTPUTS_DIR / "code_shot_3_predict.png",
    )


def set_paragraphs(
    text_frame,
    items: list[tuple[str, bool, int, RGBColor]],
    space_after: int = 8,
) -> None:
    """Populate a text_frame with formatted paragraphs."""
    text_frame.clear()
    text_frame.word_wrap = True
    for idx, (text, bold, size_pt, color) in enumerate(items):
        p = text_frame.paragraphs[0] if idx == 0 else text_frame.add_paragraph()
        p.space_after = Pt(space_after)
        run = p.add_run()
        run.text = text
        run.font.name = "Trebuchet MS"
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.color.rgb = color


def add_textbox_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, bool, int, RGBColor]],
    space_after: int = 8,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    set_paragraphs(box.text_frame, items, space_after=space_after)


def clear_empty_result_placeholders(slide) -> None:
    """Remove unused template helper shapes on agenda/result slides cleanly."""
    for sh in list(slide.shapes):
        if sh.name.startswith("Text Placeholder 30"):
            sp = sh._element
            sp.getparent().remove(sp)


def build_presentation() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    generate_code_cards(metrics)

    prs = Presentation(str(TEMPLATE_PATH))
    eda = metrics["eda"]
    model_rows = metrics["model_metrics"]
    best_row = model_rows[0]

    # --- Slide 1: Cover ---
    s1 = prs.slides[0]
    s1.shapes[0].left = Inches(0.35)
    s1.shapes[0].width = Inches(6.2)
    s1.shapes[0].height = Inches(1.1)
    set_paragraphs(
        s1.shapes[0].text_frame,
        [
            ("Name: Anurag Singh", True, 16, DARK_SLATE),
            ("College Name: [Enter Your College / University Name]", True, 16, DARK_SLATE),
        ],
        space_after=6,
    )
    s1.shapes[1].width = Inches(6.2)
    set_paragraphs(
        s1.shapes[1].text_frame,
        [("Project Title – Water Quality Prediction and Analysis", True, 28, TEAL_BLUE)],
        space_after=4,
    )
    s1.shapes[4].left = Inches(0.35)
    s1.shapes[4].top = Inches(5.15)
    s1.shapes[4].width = Inches(6.2)
    set_paragraphs(
        s1.shapes[4].text_frame,
        [("AICTE STU ID: [Enter Your AICTE Student ID from Offer Letter]", True, 14, DARK_SLATE)],
        space_after=2,
    )

    # --- Slide 2: Problem Statement ---
    s2 = prs.slides[1]
    set_paragraphs(
        s2.shapes[1].text_frame,
        [("PROBLEM STATEMENT", True, 34, TEAL_BLUE)],
        space_after=4,
    )
    s2.shapes[0].left = Inches(0.83)
    s2.shapes[0].top = Inches(1.70)
    s2.shapes[0].width = Inches(7.65)
    s2.shapes[0].height = Inches(4.9)
    set_paragraphs(
        s2.shapes[0].text_frame,
        [
            ("• Safe drinking water depends on multiple interacting physical and chemical factors (pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity).", False, 15, DARK_SLATE),
            ("• Raw measurement spreadsheets do not immediately reveal non-linear relationships or combined potability thresholds.", False, 15, DARK_SLATE),
            (f"• Real-world data challenges in water_potability.csv ({eda['rows']} samples): substantial missing values in Sulfate ({eda['missing_pct']['Sulfate']}%), pH ({eda['missing_pct']['ph']}%), and Trihalomethanes ({eda['missing_pct']['Trihalomethanes']}%), plus moderate class imbalance ({eda['class_pct']['0']}% Non-Potable vs. {eda['class_pct']['1']}% Potable).", False, 15, DARK_SLATE),
            ("• Goal: Build a leak-free ML classification pipeline to clean the data, compare models fairly, and evaluate potability prediction as an early screening aid.", True, 15, TEAL_BLUE),
        ],
        space_after=10,
    )

    # --- Slide 3: Project Description ---
    s3 = prs.slides[2]
    set_paragraphs(
        s3.shapes[0].text_frame,
        [("Project Description", True, 34, TEAL_BLUE)],
        space_after=4,
    )
    add_textbox_bullets(
        s3,
        left=0.72,
        top=1.80,
        width=11.8,
        height=5.0,
        items=[
            ("1. Data Audit & Cleaning:", True, 16, TEAL_BLUE),
            (f"   Inspected {eda['rows']} rows × {eda['columns']} columns, verified {eda['duplicates']} duplicate rows, and quantified missingness and 61%/39% class imbalance.", False, 14.5, DARK_SLATE),
            ("2. Leak-Free Preprocessing Pipeline:", True, 16, TEAL_BLUE),
            ("   Applied an 80/20 stratified train-test split (2,620 train / 656 test) before fitting SimpleImputer(strategy='median') and StandardScaler strictly inside scikit-learn Pipelines.", False, 14.5, DARK_SLATE),
            ("3. Model Training & Hyperparameter Tuning:", True, 16, TEAL_BLUE),
            ("   Trained and compared 8 models—Logistic Regression (Standard & Balanced), Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, and 5-fold GridSearchCV-tuned Random Forest.", False, 14.5, DARK_SLATE),
            ("4. Evaluation, Interpretability & Deliverables:", True, 16, TEAL_BLUE),
            (f"   Evaluated via Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and Feature Importance. Top F1 & ROC-AUC model: {best_row['Model']} (F1={best_row['F1_Score']:.4f}, ROC-AUC={best_row['ROC_AUC']:.4f}).", False, 14.5, DARK_SLATE),
        ],
        space_after=7,
    )

    # --- Slide 4: End Users ---
    s4 = prs.slides[3]
    set_paragraphs(
        s4.shapes[1].text_frame,
        [("WHO ARE THE END USERS?", True, 34, TEAL_BLUE)],
        space_after=4,
    )
    s4.shapes[0].left = Inches(0.79)
    s4.shapes[0].top = Inches(1.90)
    s4.shapes[0].width = Inches(11.6)
    s4.shapes[0].height = Inches(4.7)
    set_paragraphs(
        s4.shapes[0].text_frame,
        [
            ("• Municipal Water Treatment Engineers & Plant Operators:", True, 16, TEAL_BLUE),
            ("   Use ML screening scores to flag batches requiring priority re-testing or chemical adjustment.", False, 14.5, DARK_SLATE),
            ("• Environmental & Public Health Screening Teams / NGOs:", True, 16, TEAL_BLUE),
            ("   Triage field water sources in rural or resource-constrained communities before dispatching full lab panels.", False, 14.5, DARK_SLATE),
            ("• Water Quality Researchers & Policy Analysts:", True, 16, TEAL_BLUE),
            ("   Study which physicochemical features (e.g., pH, Sulfate, Hardness, Solids) drive potability classifications.", False, 14.5, DARK_SLATE),
            ("• Important Safety Boundary:", True, 16, RGBColor(0xC0, 0x39, 0x2B)),
            ("   ML predictions provide early screening support only and CANNOT replace certified laboratory microbiological/toxicological testing.", False, 14.5, DARK_SLATE),
        ],
        space_after=7,
    )

    # --- Slide 5: Technology Used ---
    s5 = prs.slides[4]
    set_paragraphs(
        s5.shapes[3].text_frame,
        [("Technology Used", True, 34, TEAL_BLUE)],
        space_after=4,
    )
    s5.shapes[2].left = Inches(2.25)
    s5.shapes[2].top = Inches(1.65)
    s5.shapes[2].width = Inches(10.3)
    s5.shapes[2].height = Inches(5.1)
    set_paragraphs(
        s5.shapes[2].text_frame,
        [
            ("• Programming Language & Environment:", True, 16, TEAL_BLUE),
            ("   Python 3.12, Jupyter Notebook, uv Virtual Environment", False, 15, DARK_SLATE),
            ("• Data Manipulation & Preprocessing:", True, 16, TEAL_BLUE),
            ("   pandas, numpy, scikit-learn (Pipeline, SimpleImputer, StandardScaler, StratifiedKFold)", False, 15, DARK_SLATE),
            ("• Machine Learning Algorithms:", True, 16, TEAL_BLUE),
            ("   Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, GridSearchCV", False, 15, DARK_SLATE),
            ("• Visualization & Model Persistence:", True, 16, TEAL_BLUE),
            ("   matplotlib, seaborn, joblib (.joblib saved pipelines), python-pptx", False, 15, DARK_SLATE),
        ],
        space_after=8,
    )

    # --- Slides 6-10: RESULTS ---
    result_slides_spec = [
        (
            5,
            "RESULTS — 1. Data Audit, Class Balance & Missing Values",
            OUTPUTS_DIR / "code_shot_1_eda.png",
            OUTPUTS_DIR / "01_class_balance_and_missing.png",
            "0 duplicates | Missing: Sulfate 23.84%, pH 14.99%, Trihalomethanes 4.95% | Imbalance: 60.99% Non-Potable vs 39.01% Potable",
        ),
        (
            6,
            "RESULTS — 2. Feature Distributions & Correlations",
            OUTPUTS_DIR / "02_feature_distributions.png",
            OUTPUTS_DIR / "03_correlation_heatmap.png",
            "Overlapping distributions & near-zero linear correlations explain why non-linear tree ensembles outperform linear models.",
        ),
        (
            7,
            "RESULTS — 3. Leak-Free Pipelines & Model Comparison",
            OUTPUTS_DIR / "code_shot_2_models.png",
            OUTPUTS_DIR / "05_model_comparison.png",
            f"Best F1 & ROC-AUC: {best_row['Model']} (F1={best_row['F1_Score']:.4f}, ROC-AUC={best_row['ROC_AUC']:.4f}, Acc={best_row['Accuracy']:.4f}).",
        ),
        (
            8,
            "RESULTS — 4. Confusion Matrices & Feature Importance",
            OUTPUTS_DIR / "06_confusion_matrices.png",
            OUTPUTS_DIR / "07_feature_importance.png",
            "Top drivers across Random Forest & Permutation Importance: pH, Sulfate, Hardness, Solids, and Chloramines.",
        ),
    ]

    for slide_idx, title_text, left_img, right_img, caption in result_slides_spec:
        sl = prs.slides[slide_idx]
        clear_empty_result_placeholders(sl)
        sl.shapes[1].left = Inches(0.65)
        sl.shapes[1].top = Inches(0.35)
        sl.shapes[1].width = Inches(12.0)
        set_paragraphs(sl.shapes[1].text_frame, [(title_text, True, 26, TEAL_BLUE)], space_after=2)

        # Subtitle caption where '[Add screen shots of your code ]' was
        sub_sh = [sh for sh in sl.shapes if sh.name == "Text Placeholder 1"][0]
        sub_sh.left = Inches(0.65)
        sub_sh.top = Inches(1.12)
        sub_sh.width = Inches(12.0)
        sub_sh.height = Inches(0.55)
        set_paragraphs(sub_sh.text_frame, [(caption, False, 13.5, MUTED_GRAY)], space_after=2)

        sl.shapes.add_picture(str(left_img), Inches(0.55), Inches(1.80), width=Inches(5.95))
        sl.shapes.add_picture(str(right_img), Inches(6.75), Inches(1.80), width=Inches(6.05))

    # --- Slide 10 (index 9): Complete Metrics Table + Sample Prediction ---
    s10 = prs.slides[9]
    clear_empty_result_placeholders(s10)
    s10.shapes[1].left = Inches(0.65)
    s10.shapes[1].top = Inches(0.35)
    s10.shapes[1].width = Inches(12.0)
    set_paragraphs(
        s10.shapes[1].text_frame,
        [("RESULTS — 5. Model Metrics Table & Sample Prediction", True, 26, TEAL_BLUE)],
        space_after=2,
    )
    sub10 = [sh for sh in s10.shapes if sh.name == "Text Placeholder 1"][0]
    sub10.left = Inches(0.65)
    sub10.top = Inches(1.12)
    sub10.width = Inches(12.0)
    sub10.height = Inches(0.55)
    set_paragraphs(
        sub10.text_frame,
        [("Held-out stratified test set (n=656) comparison across all 8 models & saved pipeline inference test:", False, 13.5, MUTED_GRAY)],
        space_after=2,
    )

    # Native PPTX table on left
    cols = ["Model", "CV F1", "Acc", "Prec", "Rec", "F1", "AUC"]
    table_shape = s10.shapes.add_table(
        len(model_rows) + 1, len(cols), Inches(0.45), Inches(1.85), Inches(6.95), Inches(4.55)
    )
    tbl = table_shape.table
    col_widths = [2.45, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75]
    for ci, w in enumerate(col_widths):
        tbl.columns[ci].width = Inches(w)

    for ci, h in enumerate(cols):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL_BLUE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = "Trebuchet MS"
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(model_rows, start=1):
        vals = [
            row["Model"],
            f"{row['CV_F1_Mean']:.3f}",
            f"{row['Accuracy']:.3f}",
            f"{row['Precision']:.3f}",
            f"{row['Recall']:.3f}",
            f"{row['F1_Score']:.3f}",
            f"{row['ROC_AUC']:.3f}",
        ]
        is_best = ri == 1
        for ci, val in enumerate(vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xDF, 0xF0, 0xFA) if is_best else (SOFT_BG if ri % 2 == 0 else WHITE)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Trebuchet MS"
            r.font.size = Pt(10.5)
            r.font.bold = is_best
            r.font.color.rgb = DARK_SLATE

    s10.shapes.add_picture(str(OUTPUTS_DIR / "code_shot_3_predict.png"), Inches(7.55), Inches(1.85), width=Inches(5.35))

    # --- Slide 11: Future Scope ---
    s11 = prs.slides[10]
    clear_empty_result_placeholders(s11)
    set_paragraphs(s11.shapes[1].text_frame, [("Future Scope", True, 34, TEAL_BLUE)], space_after=4)
    add_textbox_bullets(
        s11,
        left=0.74,
        top=1.70,
        width=11.8,
        height=5.0,
        items=[
            ("• Richer Sensor & Lab Features:", True, 16, TEAL_BLUE),
            ("   Integrate microbiological indicators (E. coli, coliform count), heavy metals (lead, arsenic), and nitrates to capture true safety risks.", False, 14.5, DARK_SLATE),
            ("• Threshold Optimization & Imbalance Handling:", True, 16, TEAL_BLUE),
            ("   Tune decision thresholds and evaluate SMOTE/cost-sensitive learning to minimize dangerous False Positives (non-potable water predicted potable).", False, 14.5, DARK_SLATE),
            ("• Real-Time IoT & Web Screening Dashboard:", True, 16, TEAL_BLUE),
            ("   Deploy the saved .joblib pipeline behind a Streamlit/FastAPI interface connected to live IoT water quality probes.", False, 14.5, DARK_SLATE),
            ("• Explainable AI (SHAP):", True, 16, TEAL_BLUE),
            ("   Provide per-sample feature attributions so engineers see exactly why a sample was flagged.", False, 14.5, DARK_SLATE),
        ],
        space_after=8,
    )

    # --- Slide 12: GitHub Link ---
    s12 = prs.slides[11]
    clear_empty_result_placeholders(s12)
    set_paragraphs(s12.shapes[1].text_frame, [("GitHub Link", True, 34, TEAL_BLUE)], space_after=4)
    add_textbox_bullets(
        s12,
        left=0.74,
        top=1.85,
        width=11.8,
        height=4.6,
        items=[
            ("Repository URL: [Insert Your GitHub Repository Link Here]", True, 18, TEAL_BLUE),
            ("", False, 10, DARK_SLATE),
            ("Included Project Deliverables:", True, 16, DARK_SLATE),
            ("• Water_Quality_Prediction.ipynb — Complete documented & executed Jupyter Notebook", False, 14.5, DARK_SLATE),
            ("• src/train_and_evaluate.py & src/predict.py — Reproducible training & CLI inference scripts", False, 14.5, DARK_SLATE),
            ("• models/best_water_potability_model.joblib — Saved leak-free scikit-learn Pipeline", False, 14.5, DARK_SLATE),
            ("• outputs/ — EDA plots, model comparison tables, confusion matrices & feature importance charts", False, 14.5, DARK_SLATE),
            ("• README.md & requirements.txt — Setup instructions & honest dataset limitations", False, 14.5, DARK_SLATE),
        ],
        space_after=7,
    )

    # --- Slide 13: VOIS Certificate ---
    s13 = prs.slides[12]
    clear_empty_result_placeholders(s13)
    cert_path = OUTPUTS_DIR / "vois_certificate.png"
    if cert_path.exists():
        cert_height = 5.15
        cert_width = cert_height * (2500 / 1768)
        cert_left = (prs.slide_width.inches - cert_width) / 2
        s13.shapes.add_picture(
            str(cert_path),
            Inches(cert_left),
            Inches(1.65),
            height=Inches(cert_height),
        )
    else:
        add_textbox_bullets(
            s13,
            left=0.74,
            top=2.10,
            width=11.8,
            height=4.3,
            items=[
                ("[Insert Screenshot / Image of Your VOIS 'Introduction to Machine Learning' Course Completion Certificate Here]", True, 18, TEAL_BLUE),
                ("", False, 10, DARK_SLATE),
                ("Tip: In PowerPoint, go to Insert → Pictures → This Device and place your certificate image neatly inside this area.", False, 14, MUTED_GRAY),
            ],
            space_after=8,
        )

    # --- Slide 14: Thank you (clean up stray dot placeholders) ---
    s14 = prs.slides[13]
    for sh in list(s14.shapes):
        if sh.has_text_frame and sh.text_frame.text.strip() in {".", ""}:
            sp = sh._element
            sp.getparent().remove(sp)

    prs.save(str(OUTPUT_PPTX_PATH))
    print(f"Saved presentation to {OUTPUT_PPTX_PATH}")


if __name__ == "__main__":
    build_presentation()
