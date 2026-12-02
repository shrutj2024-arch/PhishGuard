import sys
import os

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
import pandas as pd
from app import extract_url_features

df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

feature_names = [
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
    "IsHTTPS",
]

for _, row in df.head(5).iterrows():
    url = str(row["URL"])
    calculated = extract_url_features(url)

    print("\nURL:", url)

    for name in feature_names:
        expected = float(row[name])
        actual = float(calculated[name])

        status = "OK" if abs(expected - actual) < 0.001 else "DIFFERENT"

        print(
            f"{name}: dataset={expected}, "
            f"calculated={actual:.6f} [{status}]"
        )
