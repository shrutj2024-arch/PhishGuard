
import pandas as pd
import string
from urllib.parse import urlparse

df = pd.read_csv("datasets/PhiUSIIL_Phishing_URL_Dataset.csv")

for index, row in df.head(10).iterrows():

    url = str(row["URL"])
    parsed = urlparse(url)

    domain = str(row["Domain"])
    hostname = parsed.hostname or ""

    # Different character counts
    print("\n" + "=" * 55)
    print("URL:", url)

    print("\n--- LENGTH ---")
    print("Raw URL length:", len(url))
    print("Dataset URLLength:", row["URLLength"])

    print("\n--- LETTER COUNTS ---")
    print("Letters in complete URL:",
          sum(c.isalpha() for c in url))

    print("Letters in hostname:",
          sum(c.isalpha() for c in hostname))

    print("Letters excluding www:",
          sum(c.isalpha() for c in hostname.replace("www.", "")))

    print("Letters excluding protocol:",
          sum(c.isalpha() for c in url.replace("https://", "")))

    print("Dataset letter count:",
          row["NoOfLettersInURL"])

    print("\n--- SPECIAL CHARACTERS ---")
    print("Punctuation in complete URL:",
          sum(c in string.punctuation for c in url))

    print("Punctuation in hostname:",
          sum(c in string.punctuation for c in hostname))

    print("Punctuation in domain:",
          sum(c in string.punctuation for c in domain))

    print("Dataset special count:",
          row["NoOfOtherSpecialCharsInURL"])

print("\nINSPECTION COMPLETED")
