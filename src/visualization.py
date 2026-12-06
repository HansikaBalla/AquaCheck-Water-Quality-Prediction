
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_excel(
    BASE_DIR / "dataset" / "water_potability.xlsx"
)

# Create image directory
IMAGE_DIR = BASE_DIR / "images"
IMAGE_DIR.mkdir(exist_ok=True)

# Features
features = df.drop("Potability", axis=1).columns

sns.set_theme(style="whitegrid")

# 1. Potability Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Potability")

plt.title("Water Potability Distribution")
plt.xlabel("Potability (0 = Non-potable, 1 = Potable)")
plt.ylabel("Number of Samples")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "potability_distribution.png")
plt.show()
plt.close()


# 2. Correlation Heatmap
plt.figure(figsize=(11, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Water Quality Correlation Heatmap")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "correlation_heatmap.png")
plt.show()
plt.close()


# 3. Feature Distribution Histograms
df[features].hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Water Quality Feature Distributions")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "feature_distributions.png")
plt.show()
plt.close()


# 4. Boxplots
fig, axes = plt.subplots(3, 3, figsize=(14, 11))

for feature, ax in zip(features, axes.flatten()):
    sns.boxplot(data=df, y=feature, ax=ax)
    ax.set_title(feature)

plt.suptitle("Outlier Analysis of Water Quality Features")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "outlier_analysis.png")
plt.show()
plt.close()

print("All visualizations created successfully!")

print("\nSaved graphs:")
for file in IMAGE_DIR.glob("*.png"):
    print(file.name)
