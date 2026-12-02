import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


# Load dataset
file_path = "datasets/SMSSpamCollection"

df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["label", "message"]
)


# Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# Separate input and output
X = df["message"]
y = df["label"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)


# Learn vocabulary from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Convert testing data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)


print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)