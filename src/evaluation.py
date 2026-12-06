
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "water_potability.xlsx"
MODEL_DIR = BASE_DIR / "models"
IMAGE_DIR = BASE_DIR / "images"

# Load dataset
df = pd.read_excel(DATA_PATH)

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.joblib"
    ),
    "Decision Tree": joblib.load(
        MODEL_DIR / "decision_tree.joblib"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )
}

sns.set_theme(style="whitegrid")

# 1. Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, model) in zip(axes, models.items()):

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-potable", "Potable"],
        yticklabels=["Non-potable", "Potable"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "confusion_matrices.png")
plt.show()
plt.close()


# 2. ROC Curve Comparison
plt.figure(figsize=(8, 6))

for name, model in models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    auc = roc_auc_score(y_test, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()
plt.savefig(IMAGE_DIR / "roc_curve.png")
plt.show()
plt.close()


# 3. Random Forest Feature Importance
rf_model = models["Random Forest"].named_steps["model"]

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance:")
print(importance.to_string(index=False))

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(IMAGE_DIR / "feature_importance.png")
plt.show()
plt.close()

print("\nEvaluation completed successfully!")
