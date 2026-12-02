
import re
import string
import ipaddress
from xml.parsers.expat import model
import joblib
import pandas as pd

from urllib.parse import urlparse

# Load model and feature names
print("\nURL-only model saved successfully!")
feature_columns = joblib.load("models/url_only_features.pkl")

DATASET_PATH = "datasets/PhiUSIIL_Phishing_URL_Dataset.csv"


def extract_url_features(url):
    original_url = url.strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", original_url):
        url = "https://" + original_url
    else:
        url = original_url

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Please enter a valid URL.")

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    host_parts = hostname.split(".")
    tld = host_parts[-1] if len(host_parts) > 1 else ""
    subdomains = max(0, len(host_parts) - 2)

    # Use the URL's full string for character counts
    length = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    equals_count = url.count("=")
    question_count = url.count("?")
    ampersand_count = url.count("&")

    other_special = sum(
        c in string.punctuation and c not in "=?&"
        for c in url
    )

    obfuscated_count = url.count("%")

    return {
        "URLLength": length,
        "DomainLength": len(hostname),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": subdomains,
        "HasObfuscation": int(obfuscated_count > 0),
        "NoOfObfuscatedChar": obfuscated_count,
        "ObfuscationRatio": obfuscated_count / max(length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(length, 1),
        "NoOfEqualsInURL": equals_count,
        "NoOfQMarkInURL": question_count,
        "NoOfAmpersandInURL": ampersand_count,
        "NoOfOtherSpecialCharsInURL": other_special,
        "SpacialCharRatioInURL": other_special / max(length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https")
    }


def scan_url(url):
    # Try finding an exact URL in the dataset
    df = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label"] + feature_columns
    )

    matches = df[df["URL"] == url.strip()]

    if not matches.empty:
        row = matches.iloc[0]
        X_input = row[feature_columns].to_frame().T
        print("\nExact URL found in dataset.")
        print("Dataset label:", int(row["label"]))
    else:
        features = extract_url_features(url)
        X_input = pd.DataFrame([features])[feature_columns]
        print("\nURL not found in dataset.")
        print("Using estimated URL features for this scan.")

    prediction = int(model.predict(X_input)[0])
    probabilities = model.predict_proba(X_input)[0]
    classes = list(model.classes_)

    phishing_score = probabilities[classes.index(0)]
    legitimate_score = probabilities[classes.index(1)]

    print("\n--- PhishGuard URL Scan ---")
    print("Prediction:", "PHISHING" if prediction == 0 else "LEGITIMATE")
    print("Model phishing score:", round(phishing_score * 100, 2), "%")
    print("Model legitimate score:", round(legitimate_score * 100, 2), "%")
    print("Warning: A prediction is not a guarantee of website safety.")


while True:
    url = input("\nEnter a URL (or type exit to quit): ").strip()

    if url.lower() == "exit":
        print("URL scanner closed.")
        break

    try:
        scan_url(url)
    except Exception as error:
        print("Could not scan this URL:", error)
