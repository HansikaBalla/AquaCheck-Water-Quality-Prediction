
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_excel(
    BASE_DIR / "dataset" / "water_potability.xlsx"
)

X = df.drop("Potability", axis=1)
y = df["Potability"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        max_features="log2",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=500,
        max_depth=30,
        max_features=None,
        min_samples_split=10,
        min_samples_leaf=2,
        criterion="entropy",
        random_state=42,
        n_jobs=-1
    )
}

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    print("\n", "=" * 45)
    print(name)
    print("=" * 45)

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        matrix = confusion_matrix(y, predictions)

        recall_nonpotable = recall_score(
            y,
            predictions,
            pos_label=0
        )

        recall_potable = recall_score(
            y,
            predictions,
            pos_label=1
        )

        accuracy = np.mean(predictions == y)

        print(f"\nThreshold: {threshold}")
        print("Accuracy:", round(accuracy, 4))
        print("Non-potable Recall:", round(recall_nonpotable, 4))
        print("Potable Recall:", round(recall_potable, 4))
        print("Confusion Matrix:")
        print(matrix)

print("\nThreshold experiment completed!")
