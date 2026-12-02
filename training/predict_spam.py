import joblib


# Load saved model
model = joblib.load("models/spam_model.pkl")

# Load saved TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# Take user input
message = input("\nEnter your message/email: ")


# Convert message into TF-IDF
message_tfidf = vectorizer.transform([message])


# Make prediction
prediction = model.predict(message_tfidf)[0]

# Get probability
probability = model.predict_proba(message_tfidf)[0]


# Display result
if prediction == 1:
    print("\n🚨 SPAM DETECTED")
    print("Spam Probability:", round(probability[1] * 100, 2), "%")
else:
    print("\n✅ NOT SPAM")
    print("Spam Probability:", round(probability[1] * 100, 2), "%")