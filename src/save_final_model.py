
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load the selected tuned model
model = joblib.load(
    BASE_DIR / "models" / "random_forest_tuned.joblib"
)

# Save as final model
joblib.dump(
    model,
    BASE_DIR / "models" / "water_quality_model.joblib"
)

print("Final Water Quality Prediction model saved successfully!")
