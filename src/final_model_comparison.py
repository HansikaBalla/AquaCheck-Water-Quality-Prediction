
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import make_scorer, recall_score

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
    "Tuned Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        max_features="log2",
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Tuned Extra Trees": ExtraTreesClassifier(
        n_estimators=500,
        max_depth=30,
        max_features=None,
        min_samples_split=10,
        min_samples_leaf=2,
        criterion="entropy",
        random_state=42,
        n_jobs=-1
    ),

    "Tuned CatBoost": CatBoostClassifier(
        iterations=700,
        depth=7,
        learning_rate=0.01,
        l2_leaf_reg=1,
        verbose=0,
        random_seed=42,
        thread_count=1
    )
}

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "non_potable_recall": make_scorer(
        recall_score,
        pos_label=0
    )
}

results = []

print("\nFINAL MODEL COMPARISON")

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    result = {
        "Model": name,
        "Accuracy": np.mean(scores["test_accuracy"]),
        "Balanced Accuracy": np.mean(scores["test_balanced_accuracy"]),
        "F1 Score": np.mean(scores["test_f1"]),
        "ROC-AUC": np.mean(scores["test_roc_auc"]),
        "Non-Potable Recall": np.mean(
            scores["test_non_potable_recall"]
        )
    }

    results.append(result)

comparison = pd.DataFrame(results)

print(
    comparison.round(4).to_string(index=False)
)

comparison.to_csv(
    BASE_DIR / "final_model_comparison.csv",
    index=False
)

print("\nResults saved to final_model_comparison.csv")
