import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(BASE_DIR / "dataset" / "water_potability.xlsx")

# Separate input features and target
X = df.drop("Potability", axis=1)
y = df["Potability"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)
# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
from sklearn.impute import SimpleImputer

# Create median imputer
imputer = SimpleImputer(strategy="median")

# Learn medians from training data only
X_train_clean = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns,
    index=X_train.index
)

# Apply the same medians to testing data
X_test_clean = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns,
    index=X_test.index
)

print("\nMissing values after imputation:")
print(X_train_clean.isnull().sum())

print("\nTraining data shape:", X_train_clean.shape)
print("Testing data shape:", X_test_clean.shape)