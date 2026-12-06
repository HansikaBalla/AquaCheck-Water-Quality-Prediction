
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(BASE_DIR / "dataset" / "water_potability.xlsx")

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Same test split used during original training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load both models
models = {
    "Original Random Forest": joblib.load(
        BASE_DIR / "models" / "random_forest.joblib"
    ),
    "Tuned Random Forest": joblib.load(
        BASE_DIR / "models" / "random_forest_tuned.joblib"
    )
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Non-Potable Recall": recall_score(
            y_test, predictions, pos_label=0, zero_division=0
        )
    })

    print(f"\n{name}")
    print(classification_report(y_test, predictions))

comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(BASE_DIR / "model_comparison_tuned.csv", index=False)

print("\nComparison saved successfully!")
