import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Column names from UCI documentation
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target"
]

# Load data
df = pd.read_csv("data/processed.cleveland.data", names=columns)

# Replace missing values marked as "?"
df.replace("?", pd.NA, inplace=True)
df.dropna(inplace=True)

# Convert all columns to numeric
df = df.apply(pd.to_numeric)

# Convert target into binary
df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

# Split
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
