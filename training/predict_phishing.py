import joblib

# Load saved phishing model
model = joblib.load("models/phishing_model.pkl")

# Load saved TF-IDF vectorizer
vectorizer = joblib.load("models/phishing_tfidf_vectorizer.pkl")

# Take email input
email = input("\nEnter email text: ")

# Convert email into TF-IDF
email_tfidf = vectorizer.transform([email])

# Prediction
prediction = model.predict(email_tfidf)[0]

# Probability
probability = model.predict_proba(email_tfidf)[0]

# Display result
if prediction == 1:
    print("\n🚨 PHISHING EMAIL DETECTED")
    print("Phishing Probability:", round(probability[1] * 100, 2), "%")
else:
    print("\n✅ LEGITIMATE EMAIL")
    print("Phishing Probability:", round(probability[1] * 100, 2), "%")