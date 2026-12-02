import pandas as pd

file_path = "datasets/PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(file_path, usecols=["URL", "label"])

# Exact URL match
target = "https://example.com"

matches = df[
    df["URL"].astype(str).str.strip().str.lower() == target.lower()
]

print("Exact matches:", len(matches))

if len(matches) > 0:
    print(matches[["URL", "label"]].to_string(index=False))
else:
    print("Exact URL dataset mein nahi mili.")

# Dataset ke label distribution ko bhi check karo
print("\nDataset label counts:")
print(df["label"].value_counts())