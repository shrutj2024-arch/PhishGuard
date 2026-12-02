
import pandas as pd

# Load the URL dataset
df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

# Features that can be calculated directly from a URL
url_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

# Prepare features and target

print("\n--- URL feature examples from dataset ---")

for _, row in df.head(10).iterrows():
    print("\nURL:", row["URL"])
    print("URLLength:", row["URLLength"])
    print("Domain:", row["Domain"])
    print("NoOfLettersInURL:", row["NoOfLettersInURL"])
    print("LetterRatioInURL:", row["LetterRatioInURL"])
    print("NoOfOtherSpecialCharsInURL:",
          row["NoOfOtherSpecialCharsInURL"])
    print("SpacialCharRatioInURL:",
          row["SpacialCharRatioInURL"])

X = df[url_features]
y = df["label"]

print("Dataset loaded successfully!")
print("Number of selected features:", len(url_features))
print("Feature dataset shape:", X.shape)
print("\nSelected features:")
print(X.columns.tolist())

print("\nLabel counts:")
print(y.value_counts())


# Check missing values
print("\nMissing values in selected features:")
print(X.isnull().sum())

print("\nTotal missing feature values:", X.isnull().sum().sum())

print("\nMissing target labels:", y.isnull().sum())

# Check infinite values
import numpy as np

print(
    "\nTotal infinite feature values:",
    np.isinf(X.select_dtypes(include="number")).sum().sum()
)


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib
import os

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Create and train the model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\nTraining URL-only model...")
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model and feature names
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/url_only_model.pkl")
joblib.dump(url_features, "models/url_only_features.pkl")

print("\nURL-only model saved successfully!")
print("Model: models/url_only_model.pkl")
print("Features: models/url_only_features.pkl")
