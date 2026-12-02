import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# 1. Load dataset
file_path = "datasets/SMSSpamCollection"

df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["label", "message"]
)


# 2. Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# 3. Separate input and output
X = df["message"]
y = df["label"]


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 5. Convert text into TF-IDF numbers
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# 6. Create Machine Learning model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)


# 7. Train the model
model.fit(X_train_tfidf, y_train)
# Save the trained model
joblib.dump(model, "models/spam_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# 8. Make predictions
y_pred = model.predict(X_test_tfidf)


# 9. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Spam Classifier Trained Successfully!")
print("Accuracy:", accuracy)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

print("\nModel Evaluation:")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(cm)