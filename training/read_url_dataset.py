import pandas as pd

file_path ="datasets/PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset information:")
print(df.info())

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nUnique labels:")
print(df["label"].unique())

from sklearn.model_selection import train_test_split

# Features
X = df.drop(columns=["label", "FILENAME", "URL", "Domain", "TLD", "Title"])

# Target
y = df["label"]

print("\nFeatures shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining URL classifier...")

# Train model
model.fit(X_train, y_train)

print("URL Classifier trained successfully!")

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

import joblib

# Save trained URL classifier
joblib.dump(model, "models/url_model.pkl")

# Save feature column order for future predictions
joblib.dump(X.columns.tolist(), "models/url_features.pkl")

print("\nURL model saved successfully!")
print("Model: models/url_model.pkl")
print("Features: models/url_features.pkl")

print("\nURL-related features:")
print(X.columns.tolist())