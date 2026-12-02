
import pandas as pd
import string

df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

# Check whether dataset feature values match basic calculations
df["RawLength"] = df["URL"].astype(str).str.len()

df["CalculatedLetters"] = df["URL"].astype(str).apply(
    lambda u: sum(c.isalpha() for c in u)
)

df["CalculatedSpecial"] = df["URL"].astype(str).apply(
    lambda u: sum(c in string.punctuation for c in u)
)

print("\n========== FEATURE CONSISTENCY AUDIT ==========\n")

print("Total records:", len(df))

print("\nURLLength:")
print("Exact matches:",
      (df["URLLength"] == df["RawLength"]).sum())
print("Raw length - 1 matches:",
      (df["URLLength"] == df["RawLength"] - 1).sum())

print("\nNoOfLettersInURL:")
print("Exact matches:",
      (df["NoOfLettersInURL"] == df["CalculatedLetters"]).sum())

print("\nNoOfOtherSpecialCharsInURL:")
print("Exact matches:",
      (df["NoOfOtherSpecialCharsInURL"] == df["CalculatedSpecial"]).sum())

print("\n========== FIRST 10 MISMATCHES ==========\n")

mismatch = df[
    (df["URLLength"] != df["RawLength"]) |
    (df["NoOfLettersInURL"] != df["CalculatedLetters"]) |
    (df["NoOfOtherSpecialCharsInURL"] != df["CalculatedSpecial"])
]

for _, row in mismatch.head(10).iterrows():
    print("\nURL:", row["URL"])
    print("Dataset length:", row["URLLength"],
          "| Calculated:", row["RawLength"])
    print("Dataset letters:", row["NoOfLettersInURL"],
          "| Calculated:", row["CalculatedLetters"])
    print("Dataset special:", row["NoOfOtherSpecialCharsInURL"],
          "| Calculated:", row["CalculatedSpecial"])

print("\nAudit completed.")
