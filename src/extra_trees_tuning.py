
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(
    BASE_DIR / "dataset" / "water_potability.xlsx"
)

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", ExtraTreesClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

# Hyperparameter combinations
parameters = {
    "model__n_estimators": [300, 500, 700],
    "model__max_depth": [None, 10, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6],
    "model__max_features": ["sqrt", "log2", None],
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    pipeline,
    param_distributions=parameters,
    n_iter=30,
    scoring="accuracy",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Train using training data only
search.fit(X_train, y_train)

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Accuracy:")
print(round(search.best_score_ * 100, 2), "%")

# Save tuned candidate
joblib.dump(
    search.best_estimator_,
    BASE_DIR / "models" / "extra_trees_tuned.joblib"
)

print("\nTuned Extra Trees model saved successfully!")
