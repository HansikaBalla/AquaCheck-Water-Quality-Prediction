# 💧 AquaCheck – Water Quality Prediction System

An end-to-end Machine Learning application that predicts whether a water sample is potentially potable or non-potable based on its physicochemical properties.

Built using Python, Scikit-learn, and Streamlit, AquaCheck combines data analysis, machine learning model evaluation, and an interactive prediction dashboard.

## 📌 Project Overview

Access to safe drinking water is essential for public health. Testing water quality involves analysing several physical and chemical parameters.

AquaCheck uses machine learning classification techniques to analyse these parameters and provide a preliminary prediction of water potability.

**Project type:** Machine Learning | Classification | Web Application

## 🎯 Objectives

- Analyse important water quality parameters.
- Perform data cleaning and preprocessing.
- Explore relationships between water quality features.
- Train and compare multiple machine learning algorithms.
- Evaluate models using classification metrics.
- Develop an interactive web application for predictions.

## 📊 Dataset

The project uses the Water Potability dataset.

- **Total samples:** 3,276
- **Input features:** 9
- **Target variable:** Potability
- **Problem type:** Binary Classification

### Input Features

| Feature | Description |
|---|---|
| pH | Acidity or alkalinity of water |
| Hardness | Calcium and magnesium concentration |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic Carbon | Organic carbon concentration |
| Trihalomethanes | Trihalomethane concentration |
| Turbidity | Water clarity measurement |

**Target variable:**
- `0` – Non-potable
- `1` – Potable

Missing values are handled using median imputation.

## ⚙️ Project Workflow

1. Dataset collection and loading
2. Exploratory Data Analysis (EDA)
3. Missing-value analysis and preprocessing
4. Data visualization
5. Model training
6. Hyperparameter tuning
7. Model comparison and evaluation
8. Final model selection
9. Streamlit application development

## 🤖 Machine Learning Models

The following classification algorithms were explored:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- CatBoost

The tuned Random Forest model is used in the deployed prediction application. Other models were evaluated as candidates for comparison.

## 📈 Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy
- ROC-AUC
- Confusion Matrix

### Final Cross-Validation Comparison

| Model | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 66.45% | 63.15% | 0.6887 |
| Extra Trees | 68.31% | 62.18% | 0.7079 |
| CatBoost | 67.12% | 60.59% | 0.7006 |

*Results are from the project's 5-fold cross-validation experiments. The deployed Random Forest model achieved 65.55% accuracy on the held-out test split.*

**Model selection:** Random Forest was retained for the application as a balanced baseline candidate. Extra Trees achieved higher cross-validation accuracy, but had lower potable-class recall.

## 🖥️ Streamlit Application

AquaCheck includes an interactive dashboard that allows users to:

- Enter nine water quality parameters.
- Generate a potability prediction.
- View potable and non-potable probabilities.
- See prediction results and supporting information.
- Understand the system's purpose and limitations.

### Application Preview

The application is available locally after running the Streamlit command below.

## 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, CatBoost, XGBoost |
| Visualization | Matplotlib, Seaborn |
| Web Framework | Streamlit |
| Model Storage | Joblib |
| Development | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
AquaCheck-Water-Quality-Prediction/
│
├── app/
│   └── app.py
│
├── dataset/
│   └── water_potability.xlsx
│
├── images/
│   ├── confusion_matrices.png
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── feature_importance.png
│   ├── outlier_analysis.png
│   ├── potability_distribution.png
│   └── roc_curve.png
│
├── models/
│   └── water_quality_model.joblib
│
├── notebooks/
│   └── water_quality_analysis.ipynb
│
├── reports/
│   ├── AquaCheck_Project_Report.docx
│   ├── AquaCheck_Project_Report.pdf
│   └── generate_report.py
│
├── src/
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── hyperparameter_tuning.py
│   ├── compare_models.py
│   └── other evaluation scripts
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/HansikaBalla/AquaCheck-Water-Quality-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd AquaCheck-Water-Quality-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📑 Project Documentation

The `reports/` directory contains the detailed project report in PDF and DOCX formats, along with the Python script used to generate the report.

## ⚠️ Important Disclaimer

AquaCheck is an educational machine learning project intended for preliminary water quality screening.

Its predictions are not a substitute for laboratory testing, certified water-quality analysis, or public-health recommendations. The model's accuracy and generalization are limited by the available dataset.

Do not use its predictions alone to determine whether water is safe to drink.

## 👩‍💻 Author

**Hansika Balla**

B.Tech – Computer Science and Engineering (AI & ML)

Vignan University

## ⭐ Acknowledgements

This project was developed as part of an academic learning initiative to explore machine learning, data analysis, model evaluation, and practical AI application development.

---

**If you find this project interesting, consider giving the repository a ⭐!**
