import pandas as pd
import joblib

# Load saved model and feature names
model = joblib.load("models/url_model.pkl")
feature_columns = joblib.load("models/url_features.pkl")

# Load dataset
df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

# Select one real URL record
sample = df.iloc[[0]]

# Extract the same features used during training
X_sample = sample[feature_columns]

# Predict
prediction = model.predict(X_sample)[0]
probabilities = model.predict_proba(X_sample)[0]

print("URL:", sample["URL"].iloc[0])

if prediction == 0:
    print("Prediction: PHISHING")
else:
    print("Prediction: LEGITIMATE")

print("Phishing probability:", round(probabilities[0] * 100, 2), "%")
print("Legitimate probability:", round(probabilities[1] * 100, 2), "%")
print("Actual dataset label:", sample["label"].iloc[0])