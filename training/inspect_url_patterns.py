
import pandas as pd
import string
from urllib.parse import urlparse

df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

shown = set()

def inspect(row, category):
    url = str(row["URL"])
    parsed = urlparse(url)

    print("\n" + "=" * 60)
    print("CATEGORY:", category)
    print("URL:", url)

    print("\nDataset values:")
    print("URLLength:", row["URLLength"])
    print("Letters:", row["NoOfLettersInURL"])
    print("Special:", row["NoOfOtherSpecialCharsInURL"])

    print("\nCalculated values:")
    print("Full URL length:", len(url))
    print("Full URL letters:", sum(c.isalpha() for c in url))
    print("Full URL digits:", sum(c.isdigit() for c in url))
    print("Full URL punctuation:",
          sum(c in string.punctuation for c in url))

    print("\nURL components:")
    print("Scheme:", parsed.scheme)
    print("Hostname:", parsed.hostname)
    print("Path:", parsed.path)
    print("Query:", parsed.query)

# Find genuinely different URL structures
conditions = {
    "HTTP": df["URL"].astype(str).str.startswith("http://"),
    "Without www": ~df["URL"].astype(str).str.contains("www.", regex=False),
    "With actual path": df["URL"].astype(str).apply(
        lambda u: bool(urlparse(u).path.strip("/"))
    ),
    "With query": df["URL"].astype(str).apply(
        lambda u: bool(urlparse(u).query)
    )
}

for category, condition in conditions.items():
    print("\n\n########", category, "########")

    count = 0
    for _, row in df[condition].iterrows():
        url = str(row["URL"])

        if url not in shown:
            inspect(row, category)
            shown.add(url)
            count += 1

        if count == 3:
            break

print("\nDIAGNOSTIC COMPLETED")
