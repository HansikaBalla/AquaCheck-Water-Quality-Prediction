

\# AquaCheck – Water Quality Prediction System



\## Project Overview

AquaCheck is a machine learning-based web application that predicts water potability using physicochemical properties of water.



The system analyzes water quality parameters and predicts whether a water sample is potentially potable or non-potable.



\## Objectives

\- Analyze important water quality parameters.

\- Apply machine learning classification algorithms.

\- Compare model performance.

\- Provide an interactive prediction dashboard.

\- Support preliminary water quality screening.



\## Dataset

\- Dataset: Water Potability Dataset

\- Samples: 3,276

\- Input features: 9

\- Target: Potability

&#x20; - 0 – Non-potable

&#x20; - 1 – Potable



\## Input Features

\- pH

\- Hardness

\- Solids

\- Chloramines

\- Sulfate

\- Conductivity

\- Organic Carbon

\- Trihalomethanes

\- Turbidity



\## Machine Learning Models

\- Logistic Regression

\- Decision Tree

\- Random Forest

\- Extra Trees

\- CatBoost



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Matplotlib and Seaborn

\- Streamlit

\- CatBoost

\- XGBoost

\- Joblib



\## Application Features

\- Interactive water quality input form

\- Potability prediction

\- Prediction probability display

\- Model evaluation and visualizations

\- User-friendly dashboard



\## Project Structure

```text

waater/

├── app/

├── dataset/

├── images/

├── models/

├── notebooks/

├── reports/

├── src/

├── requirements.txt

├── README.md

└── .gitignore

```



\## Installation and Execution



\### 1. Clone the repository

```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd waater

```



\### 2. Create a virtual environment

```bash

python -m venv venv

```



\### 3. Activate the environment (Windows)

```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies

```bash

pip install -r requirements.txt

```



\### 5. Run the application

```bash

streamlit run app/app.py

```



\## Model Evaluation

The project evaluates models using:

\- Accuracy

\- Precision

\- Recall

\- F1-score

\- ROC-AUC

\- Confusion Matrix

\- Stratified 5-fold cross-validation



The tuned Random Forest achieved approximately 66.45% cross-validation accuracy, while Extra Trees achieved approximately 68.31%.



\## Disclaimer

AquaCheck is an educational machine learning project intended for preliminary screening. Its predictions are not a substitute for certified laboratory water quality testing or official drinking-water safety standards.



\## Author

B.Tech – Computer Science and Engineering (AI \& ML)



