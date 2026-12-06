
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_excel(
    BASE_DIR / "dataset" / "water_potability.xlsx"
)

X = df.drop("Potability", axis=1)
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", CatBoostClassifier(
        loss_function="Logloss",
        verbose=0,
        random_seed=42,
        thread_count=1
    ))
])

param_grid = {
    "model__iterations": [300, 500, 700, 1000],
    "model__depth": [4, 5, 6, 7, 8],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__l2_leaf_reg": [1, 3, 5, 7, 9]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_grid,
    n_iter=25,
    scoring="accuracy",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

print("\nSTARTING CATBOOST HYPERPARAMETER TUNING...")

search.fit(X_train, y_train)

print("\nBEST PARAMETERS:")
print(search.best_params_)

print(
    "\nBEST CROSS-VALIDATION ACCURACY:",
    round(search.best_score_, 4)
)

joblib.dump(
    search.best_estimator_,
    BASE_DIR / "models" / "catboost_tuned.joblib"
)

print("\nTUNED CATBOOST MODEL SAVED SUCCESSFULLY!")
