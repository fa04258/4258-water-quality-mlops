
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

os.makedirs("artifacts", exist_ok=True)

# Load dataset
df = pd.read_csv("data/set6_water_quality.csv")

# Remove duplicates
df = df.drop_duplicates()

# Separate features and target
X = df.drop("water_quality", axis=1)
y = df["water_quality"].map({
    "non_potable": 0,
    "potable": 1
})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Handle missing values
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save preprocessing objects and data
joblib.dump(imputer, "artifacts/imputer.joblib")
joblib.dump(scaler, "artifacts/scaler.joblib")
joblib.dump(
    (X_train, X_test, y_train, y_test),
    "artifacts/processed_data.joblib"
)

print("Preprocessing completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", X_train.shape[1])
