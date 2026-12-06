
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
from datetime import date

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "images"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "AquaCheck_Project_Report.docx"

# --------------------------------------------------
# DOCUMENT SETUP
# --------------------------------------------------

doc = Document()

section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

styles = doc.styles

styles["Normal"].font.name = "Calibri"
styles["Normal"].font.size = Pt(10)

for style_name in ["Heading 1", "Heading 2"]:
    styles[style_name].font.name = "Calibri"
    styles[style_name].font.color.rgb = RGBColor(31, 78, 121)

styles["Heading 1"].font.size = Pt(17)
styles["Heading 2"].font.size = Pt(13)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def add_title(text):
    paragraph = doc.add_heading(text, 0)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_paragraph(text):
    doc.add_paragraph(text)


def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(header)

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)

    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    doc.add_paragraph()


def add_image(filename, caption, width=5.8):
    path = IMAGE_DIR / filename

    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True
    else:
        add_paragraph(f"Figure not available: {filename}")


def add_bullet(text):
    doc.add_paragraph(text, style="List Bullet")


# --------------------------------------------------
# TITLE PAGE
# --------------------------------------------------

add_title("AquaCheck")
subtitle = doc.add_paragraph(
    "Machine Learning Based Water Quality Prediction System"
)
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()
p = doc.add_paragraph("PROJECT PERFORMANCE AND EVALUATION REPORT")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.runs[0].bold = True
p.runs[0].font.size = Pt(15)

doc.add_paragraph()
p = doc.add_paragraph(f"Report Date: {date.today().strftime('%d %B %Y')}")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()

# --------------------------------------------------
# 1. ABSTRACT
# --------------------------------------------------

doc.add_heading("1. Abstract", level=1)

add_paragraph(
    "AquaCheck is a machine learning-based water quality prediction "
    "system designed to classify water samples as potable or non-potable "
    "using physicochemical water quality parameters."
)

add_paragraph(
    "The project uses nine input parameters and evaluates multiple "
    "machine learning algorithms, including Logistic Regression, "
    "Decision Tree, Random Forest, Extra Trees, XGBoost and CatBoost."
)

add_paragraph(
    "Data preprocessing, missing-value imputation, model evaluation, "
    "hyperparameter tuning, feature analysis and classification "
    "threshold experiments were performed. Random Forest and Extra "
    "Trees showed useful but different classification trade-offs."
)

add_paragraph(
    "The results demonstrate that model performance must be assessed "
    "using accuracy, precision, recall, F1-score, balanced accuracy "
    "and ROC-AUC rather than accuracy alone."
)

# --------------------------------------------------
# 2. INTRODUCTION
# --------------------------------------------------

doc.add_heading("2. Introduction", level=1)

add_paragraph(
    "Water quality is an important factor affecting human health and "
    "environmental sustainability. The presence of unsuitable chemical "
    "and physical characteristics can make water unsafe for consumption."
)

add_paragraph(
    "AquaCheck applies supervised machine learning to historical water "
    "quality measurements. The model learns patterns from labelled "
    "samples and predicts whether a new sample belongs to the potable "
    "or non-potable class."
)

doc.add_heading("2.1 Project Objectives", level=2)

for item in [
    "Analyze water quality data and identify important patterns.",
    "Handle missing values using suitable imputation techniques.",
    "Train and compare different machine learning algorithms.",
    "Improve model performance through hyperparameter tuning.",
    "Evaluate models using multiple classification metrics.",
    "Develop a user-facing prediction application."
]:
    add_bullet(item)

# --------------------------------------------------
# 3. DATASET
# --------------------------------------------------

doc.add_heading("3. Dataset Description", level=1)

add_paragraph(
    "The project uses a water potability dataset containing 3,276 "
    "samples and nine input features. The target variable is Potability."
)

add_table(
    ["Dataset property", "Value"],
    [
        ["Total samples", "3,276"],
        ["Input features", "9"],
        ["Target variable", "Potability"],
        ["Class 0", "1,998 (Non-potable)"],
        ["Class 1", "1,278 (Potable)"],
        ["Duplicate rows", "0"],
        ["Missing values", "1,434"]
    ]
)

doc.add_heading("3.1 Input Features", level=2)

features = [
    "pH",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic Carbon",
    "Trihalomethanes",
    "Turbidity"
]

for feature in features:
    add_bullet(feature)

add_paragraph(
    "The target variable is encoded as 0 for non-potable and 1 for "
    "potable. The dataset labels are used for supervised classification."
)

add_image(
    "potability_distribution.png",
    "Figure 1: Distribution of potable and non-potable samples."
)

# --------------------------------------------------
# 4. DATA PREPROCESSING
# --------------------------------------------------

doc.add_heading("4. Data Preprocessing", level=1)

add_paragraph(
    "The dataset was inspected for missing values, duplicate records, "
    "feature distributions and potential outliers. No duplicate rows "
    "were identified."
)

add_table(
    ["Feature", "Missing values"],
    [
        ["pH", "491"],
        ["Sulfate", "781"],
        ["Trihalomethanes", "162"]
    ]
)

add_paragraph(
    "Missing values were handled using median imputation in the model "
    "pipelines. This allows preprocessing to be fitted on training "
    "data rather than using information from validation or test data."
)

add_paragraph(
    "A stratified train-test split was initially used with 80% training "
    "data and 20% testing data, using random_state=42."
)

add_image(
    "correlation_heatmap.png",
    "Figure 2: Correlation between water quality features."
)

add_image(
    "feature_distributions.png",
    "Figure 3: Distribution of numerical input features."
)

add_image(
    "outlier_analysis.png",
    "Figure 4: Exploratory outlier analysis."
)

# --------------------------------------------------
# 5. INITIAL MODEL TRAINING
# --------------------------------------------------

doc.add_heading("5. Initial Model Training", level=1)

add_paragraph(
    "Three initial classification algorithms were trained using "
    "preprocessing pipelines."
)

add_table(
    ["Model", "Accuracy", "Potable Recall", "ROC-AUC"],
    [
        ["Logistic Regression", "52.44%", "53.12%", "0.5474"],
        ["Decision Tree", "59.45%", "46.09%", "0.5705"],
        ["Random Forest", "64.94%", "41.80%", "0.6597"]
    ]
)

add_paragraph(
    "Random Forest produced the highest initial accuracy and ROC-AUC "
    "among these three models."
)

# --------------------------------------------------
# 6. HYPERPARAMETER TUNING
# --------------------------------------------------

doc.add_heading("6. Hyperparameter Tuning", level=1)

add_paragraph(
    "RandomizedSearchCV with stratified five-fold cross-validation "
    "was used to search for better Random Forest hyperparameters. "
    "The tuning objective was recall for the non-potable class."
)

add_paragraph(
    "The selected Random Forest configuration used 500 estimators, "
    "maximum depth 10, log2 feature selection, minimum split size 2 "
    "and minimum leaf size 1."
)

add_paragraph(
    "The best cross-validation score for the selected tuning objective "
    "was approximately 0.7872."
)

add_table(
    ["Metric", "Initial Random Forest", "Tuned Random Forest"],
    [
        ["Accuracy", "64.94%", "65.55%"],
        ["Potable Precision", "56.91%", "57.21%"],
        ["Potable Recall", "41.80%", "46.48%"],
        ["Potable F1-score", "48.20%", "51.29%"],
        ["Balanced Accuracy", "60.77%", "62.12%"],
        ["ROC-AUC", "0.6597", "0.6766"]
    ]
)

add_paragraph(
    "These results come from the earlier held-out test evaluation. "
    "Because the same holdout results were examined during model "
    "experimentation, they should not be treated as a pristine final "
    "independent performance estimate."
)

# --------------------------------------------------
# 7. ADDITIONAL MODEL EXPERIMENTS
# --------------------------------------------------

doc.add_heading("7. Additional Model Experiments", level=1)

add_paragraph(
    "Several additional experiments were conducted to investigate "
    "whether alternative algorithms and preprocessing approaches "
    "could improve performance."
)

add_table(
    ["Experiment", "Main observation"],
    [
        ["Extra Trees", "Higher accuracy and non-potable recall in some evaluations."],
        ["XGBoost", "Did not outperform the strongest candidates."],
        ["CatBoost", "Competitive ROC-AUC but lower potable recall."],
        ["KNN Imputation", "Small improvement in balanced accuracy and F1-score."],
        ["Feature Selection", "Using all nine features performed better."],
        ["Feature Scaling", "Did not produce a meaningful improvement for the tested RF setup."]
    ]
)

# --------------------------------------------------
# 8. FEATURE IMPORTANCE
# --------------------------------------------------

doc.add_heading("8. Feature Importance Analysis", level=1)

add_paragraph(
    "Random Forest feature importance was used to understand the "
    "relative contribution of input variables to the model."
)

add_table(
    ["Feature", "Importance"],
    [
        ["pH", "0.1311"],
        ["Sulfate", "0.1250"],
        ["Hardness", "0.1202"],
        ["Chloramines", "0.1162"],
        ["Solids", "0.1132"],
        ["Conductivity", "0.1018"],
        ["Turbidity", "0.0997"],
        ["Organic Carbon", "0.0967"],
        ["Trihalomethanes", "0.0960"]
    ]
)

add_image(
    "feature_importance.png",
    "Figure 5: Random Forest feature importance."
)

add_paragraph(
    "These importance values describe the model's relative use of "
    "features. They do not establish a causal relationship between "
    "a feature and water potability."
)

# --------------------------------------------------
# 9. CROSS-VALIDATION COMPARISON
# --------------------------------------------------

doc.add_heading("9. Cross-Validation Model Comparison", level=1)

add_paragraph(
    "The candidate models were compared using the same five-fold "
    "stratified cross-validation approach. Median imputation was "
    "used in the evaluated pipelines."
)

add_table(
    ["Model", "Accuracy", "Balanced Accuracy", "F1-score", "ROC-AUC"],
    [
        ["Random Forest", "66.45%", "63.15%", "52.80%", "0.6887"],
        ["Extra Trees", "68.31%", "62.18%", "45.67%", "0.7079"],
        ["CatBoost", "67.12%", "60.59%", "42.22%", "0.7006"]
    ]
)

add_paragraph(
    "Extra Trees achieved the highest accuracy and ROC-AUC in this "
    "comparison. Random Forest achieved the highest balanced accuracy "
    "and F1-score, indicating a different trade-off between the classes."
)

# --------------------------------------------------
# 10. CROSS-VALIDATION CONFUSION MATRICES
# --------------------------------------------------

doc.add_heading("10. Confusion Matrix Analysis", level=1)

add_paragraph(
    "Out-of-fold predictions were generated using five-fold "
    "cross-validation. Rows represent actual classes and columns "
    "represent predicted classes. Class 0 represents non-potable "
    "and class 1 represents potable."
)

add_table(
    ["Model", "Confusion Matrix"],
    [
        ["Random Forest", "[[1562, 436], [663, 615]]"],
        ["Extra Trees", "[[1800, 198], [840, 438]]"],
        ["CatBoost", "[[1805, 193], [884, 394]]"]
    ]
)

add_paragraph(
    "Random Forest identified more potable samples than Extra Trees "
    "and CatBoost in this comparison. Extra Trees identified a larger "
    "proportion of non-potable samples."
)

add_paragraph(
    "A false negative for the potable class means that a potable sample "
    "was predicted as non-potable. A false positive for the potable "
    "class means that a non-potable sample was predicted as potable. "
    "Both types of errors are important."
)

add_image(
    "confusion_matrices.png",
    "Figure 6: Confusion matrices from model evaluation."
)

add_image(
    "roc_curve.png",
    "Figure 7: ROC curve comparison."
)

# --------------------------------------------------
# 11. THRESHOLD EXPERIMENT
# --------------------------------------------------

doc.add_heading("11. Classification Threshold Experiment", level=1)

add_paragraph(
    "The default classification threshold of 0.50 was compared with "
    "thresholds of 0.55, 0.60, 0.65 and 0.70. The experiment used "
    "out-of-fold predicted probabilities."
)

add_table(
    ["Model", "Threshold", "Accuracy", "Non-potable Recall", "Potable Recall"],
    [
        ["Random Forest", "0.50", "66.45%", "78.18%", "48.12%"],
        ["Random Forest", "0.55", "67.25%", "90.39%", "31.06%"],
        ["Random Forest", "0.60", "66.79%", "96.15%", "20.89%"],
        ["Random Forest", "0.65", "65.54%", "98.25%", "14.40%"],
        ["Random Forest", "0.70", "63.83%", "99.20%", "8.53%"],
        ["Extra Trees", "0.50", "68.32%", "90.09%", "34.27%"],
        ["Extra Trees", "0.55", "67.58%", "94.19%", "25.98%"],
        ["Extra Trees", "0.60", "67.52%", "97.55%", "20.58%"],
        ["Extra Trees", "0.65", "66.21%", "98.65%", "15.49%"],
        ["Extra Trees", "0.70", "64.50%", "99.30%", "10.09%"]
    ]
)

add_paragraph(
    "Increasing the threshold makes the model less likely to predict "
    "the potable class. Consequently, non-potable recall increases "
    "while potable recall decreases. A very high non-potable recall "
    "does not automatically indicate a better overall model."
)

add_paragraph(
    "These threshold results are exploratory. The thresholds were "
    "examined using the same out-of-fold labels, so a final threshold "
    "must be selected using a separate validation strategy or nested "
    "cross-validation before reporting an unbiased final estimate."
)

# --------------------------------------------------
# 12. FINAL MODEL DISCUSSION
# --------------------------------------------------

doc.add_heading("12. Final Model Discussion", level=1)

add_paragraph(
    "The tuned Random Forest is the current model saved for the "
    "AquaCheck application. It provides a more balanced classification "
    "profile than the Extra Trees candidate in the reported "
    "cross-validation comparison."
)

add_paragraph(
    "Extra Trees is a useful alternative when identifying non-potable "
    "samples is the primary screening objective. However, its lower "
    "potable recall means it classifies more genuinely potable samples "
    "as non-potable."
)

add_paragraph(
    "There is no single universally best model without defining the "
    "relative cost of each classification error. The model choice "
    "should be based on the intended use and further independent "
    "validation."
)

# --------------------------------------------------
# 13. LIMITATIONS
# --------------------------------------------------

doc.add_heading("13. Limitations and Future Improvements", level=1)

for item in [
    "The current dataset contains only 3,276 samples.",
    "Some input features contain missing values.",
    "The observed classification performance is below the desired 90–95% accuracy target.",
    "Model predictions depend on the quality and representativeness of the training data.",
    "Further testing on independent water samples is required.",
    "More relevant water quality measurements and reliable labels may improve future models.",
    "The classification threshold should be selected using a separate validation procedure."
]:
    add_bullet(item)

# --------------------------------------------------
# 14. CONCLUSION
# --------------------------------------------------

doc.add_heading("14. Conclusion", level=1)

add_paragraph(
    "AquaCheck demonstrates the application of machine learning "
    "techniques to water quality classification. Several algorithms "
    "and preprocessing strategies were investigated, and their "
    "performance was compared using multiple evaluation metrics."
)

add_paragraph(
    "The experiments showed that Extra Trees achieved the highest "
    "accuracy in the reported cross-validation comparison, while "
    "Random Forest provided a stronger balance between the two "
    "classification classes."
)

add_paragraph(
    "The project establishes a foundation for an interactive water "
    "quality prediction application. Further improvements should "
    "focus on reliable data, independent validation, error analysis "
    "and careful threshold selection rather than pursuing accuracy "
    "through overfitting."
)

# --------------------------------------------------
# 15. IMPORTANT DISCLAIMER
# --------------------------------------------------

doc.add_heading("15. Important Disclaimer", level=1)

add_paragraph(
    "AquaCheck is an educational machine learning screening project. "
    "Its predictions must not be treated as proof that water is safe "
    "or unsafe to drink. Actual drinking-water safety requires "
    "appropriate laboratory testing against applicable standards "
    "and expert assessment."
)

# --------------------------------------------------
# SAVE DOCUMENT
# --------------------------------------------------

doc.save(OUTPUT_FILE)

print("\n======================================")
print("AQUACHECK REPORT GENERATED SUCCESSFULLY")
print("======================================")
print(f"Report location: {OUTPUT_FILE}")
print("File format: Microsoft Word (.docx)")
