import pandas as pd
from sklearn.model_selection import train_test_split

file_path = "datasets/SMSSpamCollection"

df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print(df.head())
print("\nDataset shape:", df.shape)

print("\nLabels:")
print(df["label"].value_counts())


# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

print("\nAfter converting labels:")
print(df.head())

print("\nNew label values:")
print(df["label"].value_counts())


# Separate messages and labels
X = df["message"]
y = df["label"]

# Split dataset into training and testing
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