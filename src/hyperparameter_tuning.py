
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(BASE_DIR / "dataset" / "water_potability.xlsx")

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# Parameters to test
parameters = {
    "model__n_estimators": [100, 200, 300, 400, 500],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"]
}

# Focus on detecting non-potable water (class 0)
scorer = make_scorer(recall_score, pos_label=0)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameters,
    n_iter=20,
    scoring=scorer,
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Train and tune using training data only
search.fit(X_train, y_train)

# Display results
print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Recall for Non-Potable Class:")
print(round(search.best_score_, 4))

# Save tuned model
joblib.dump(
    search.best_estimator_,
    BASE_DIR / "models" / "random_forest_tuned.joblib"
)

print("\nTuned model saved successfully!")
