
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split data while preserving the fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale Time and Amount using training data only
scaler = StandardScaler()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Add target column back
train_data = X_train.copy()
train_data["Class"] = y_train

test_data = X_test.copy()
test_data["Class"] = y_test

# Create output folder
Path("data/processed").mkdir(parents=True, exist_ok=True)

# Save datasets
train_data.to_csv("data/processed/train.csv", index=False)
test_data.to_csv("data/processed/test.csv", index=False)
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler saved successfully!")

print("Data preparation completed!")
print("Training records:", len(train_data))
print("Testing records:", len(test_data))
print("Fraud cases in training:", int(y_train.sum()))
print("Fraud cases in testing:", int(y_test.sum()))
