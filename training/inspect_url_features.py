import pandas as pd

# Load dataset
df = pd.read_csv(
    "datasets/PhiUSIIL_Phishing_URL_Dataset.csv"
)

# Select important columns
columns = [
    "URL",
    "URLLength",
    "Domain",
    "DomainLength",
    "TLD",
    "TLDLength",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL"
]

# Display first 10 records
print("\n========== ORIGINAL DATASET FEATURES ==========\n")

for index, row in df[columns].head(10).iterrows():

    print(f"\nRecord {index + 1}")
    print("URL:", repr(row["URL"]))
    print("URL Length:", row["URLLength"])
    print("Domain:", row["Domain"])
    print("Domain Length:", row["DomainLength"])
    print("TLD:", row["TLD"])
    print("TLD Length:", row["TLDLength"])
    print("Letters:", row["NoOfLettersInURL"])
    print("Letter Ratio:", row["LetterRatioInURL"])
    print("Special Characters:", row["NoOfOtherSpecialCharsInURL"])
    print("Special Ratio:", row["SpacialCharRatioInURL"])

print("\n========== CHECK COMPLETED ==========")