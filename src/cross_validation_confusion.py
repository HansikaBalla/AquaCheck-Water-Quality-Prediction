
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from catboost import CatBoostClassifier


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
        max_features=1.0,
        min_samples_split=10,
        min_samples_leaf=2,
        criterion="entropy",
        random_state=42,
        n_jobs=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=700,
        depth=7,
        learning_rate=0.01,
        l2_leaf_reg=1,
        verbose=0,
        random_seed=42,
        thread_count=1
    )
}


for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    predictions = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        n_jobs=1
    )

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    print("\nClassification Report:")
    print(classification_report(y, predictions))


print("\nCross-validation comparison completed!")
