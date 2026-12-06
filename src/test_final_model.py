
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

# Load final model
model = joblib.load(
    BASE_DIR / "models" / "water_quality_model.joblib"
)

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

# Generate predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

# Run checks
assert len(predictions) == len(y_test)
assert set(predictions).issubset({0, 1})
assert probabilities.shape == (len(y_test), 2)
assert np.allclose(probabilities.sum(axis=1), 1)
assert np.isfinite(probabilities).all()

accuracy = accuracy_score(y_test, predictions)

print("MODEL TESTING RESULTS")
print("---------------------")
print("Model loaded successfully!")
print("Prediction test passed!")
print("Probability test passed!")
print("Output validation passed!")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("\nAll automated tests passed!")
