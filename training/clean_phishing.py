import pandas as pd

# Load dataset
file_path = "datasets/Balanced_Dataset.csv"

df = pd.read_csv(file_path)

print("Original dataset shape:")
print(df.shape)

# Remove emails with empty body
df = df.dropna(subset=["body"])

# Remove duplicate emails
df = df.drop_duplicates(subset=["body"])

# Convert labels to integer
df["label"] = df["label"].astype(int)

print("\nAfter cleaning:")
print(df.shape)

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())
from sklearn.model_selection import train_test_split

# Features and labels
X = df["body"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=50000
)

# Fit on training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF conversion successful!")

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Create model
model = LogisticRegression(
    max_iter=1000
)

# Train model
print("\nTraining phishing classifier...")
model.fit(X_train_tfidf, y_train)

print("Phishing Classifier trained successfully!")

# Make predictions
y_pred = model.predict(X_test_tfidf)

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

# Save phishing model
joblib.dump(model, "models/phishing_model.pkl")

# Save phishing TF-IDF vectorizer
joblib.dump(vectorizer, "models/phishing_tfidf_vectorizer.pkl")

print("\nPhishing model saved successfully!")
print("Model: models/phishing_model.pkl")
print("Vectorizer: models/phishing_tfidf_vectorizer.pkl")