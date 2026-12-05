
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create artifacts folder
os.makedirs("artifacts", exist_ok=True)

# Load dataset
df = pd.read_csv("data/set6_water_quality.csv")

# Generate one EDA graph
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="water_quality")

plt.title("Water Quality Class Distribution")
plt.xlabel("Water Quality")
plt.ylabel("Number of Samples")

plt.tight_layout()

# Save graph
plt.savefig("artifacts/eda_graph.png", dpi=100)
plt.close()

print("EDA completed successfully!")
print("One EDA graph saved successfully!")
