
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(BASE_DIR / "dataset" / "water_potability.xlsx")

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Same held-out test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load existing tuned Random Forest
models = {
    "Tuned Random Forest": joblib.load(
        BASE_DIR / "models" / "random_forest_tuned.joblib"
    ),

    "Extra Trees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ))
    ])
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Non-Potable Recall": recall_score(
            y_test, predictions, pos_label=0
        ),
        "Potable Recall": recall_score(
            y_test, predictions, pos_label=1
        )
    })

    print(f"\n{name}")
    print(classification_report(y_test, predictions))

print("\nFINAL CANDIDATE COMPARISON")
print(pd.DataFrame(results).round(4).to_string(index=False))

pd.DataFrame(results).to_csv(
    BASE_DIR / "candidate_comparison.csv",
    index=False
)

print("\nCandidate comparison completed!")
