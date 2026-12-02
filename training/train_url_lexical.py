
import os
import re
import string
import ipaddress
import shutil
import joblib
import pandas as pd

from urllib.parse import urlparse
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    ROOT, "datasets", "PhiUSIIL_Phishing_URL_Dataset.csv"
)

MODEL_DIR = os.path.join(ROOT, "models")

MODEL_PATH = os.path.join(
    MODEL_DIR, "url_lexical_model.pkl"
)

FEATURE_PATH = os.path.join(
    MODEL_DIR, "url_lexical_features.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# 2. URL FEATURE EXTRACTION
# ==========================================

def extract_features(raw_url):

    url = str(raw_url).strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Invalid URL")

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    parts = hostname.split(".")
    tld = parts[-1] if len(parts) > 1 else ""

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    special = sum(
        c in string.punctuation and c not in "=?&"
        for c in url
    )

    obfuscated = url.count("%")
    length = len(url)

    return {
        "URLLength": length,
        "DomainLength": len(hostname),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": max(0, len(parts) - 2),
        "HasObfuscation": int(obfuscated > 0),
        "NoOfObfuscatedChar": obfuscated,
        "ObfuscationRatio": obfuscated / max(length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(length, 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special,
        "SpacialCharRatioInURL": special / max(length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https")
    }


# ==========================================
# 3. DOMAIN GROUPING
# ==========================================

def get_domain_group(raw_url):

    url = str(raw_url).strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    hostname = (urlparse(url).hostname or "").lower()

    if not hostname:
        raise ValueError("Invalid hostname")

    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass

    # Remove www prefix
    while hostname.startswith("www."):
        hostname = hostname[4:]

    parts = hostname.split(".")

    if len(parts) <= 2:
        return hostname

    # Common multi-part public suffixes
    multi_part_suffixes = {
        "co.uk", "org.uk", "ac.uk",
        "com.au", "net.au", "org.au",
        "co.in", "firm.in", "net.in",
        "org.in", "gen.in", "ind.in",
        "co.nz", "com.br", "com.cn",
        "com.sg", "co.jp", "com.mx"
    }

    last_two = ".".join(parts[-2:])

    if last_two in multi_part_suffixes:
        return ".".join(parts[-3:])

    return ".".join(parts[-2:])


# ==========================================
# 4. LOAD DATASET
# ==========================================

print("\n========== PHISHGUARD URL MODEL V2 ==========")

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

required_columns = {"URL", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain URL and label columns.")

df = df[["URL", "label"]].dropna().copy()

df["label"] = df["label"].astype(int)

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be 0 or 1.")

print("Dataset records:", len(df))
print("Label distribution:")
print(df["label"].value_counts().sort_index())

print("\nLabel mapping:")
print("0 = Phishing")
print("1 = Legitimate")


# ==========================================
# 5. EXTRACT FEATURES AND DOMAIN GROUPS
# ==========================================

print("\nExtracting URL features...")

feature_rows = []
domain_groups = []
valid_indices = []

for index, row in df.iterrows():

    try:
        features = extract_features(row["URL"])
        domain = get_domain_group(row["URL"])

        feature_rows.append(features)
        domain_groups.append(domain)
        valid_indices.append(index)

    except Exception:
        continue

df = df.loc[valid_indices].reset_index(drop=True)

X_all = pd.DataFrame(feature_rows)
y = df["label"].reset_index(drop=True)

groups = pd.Series(domain_groups)

print("Valid URLs:", len(X_all))
print("Unique domain groups:", groups.nunique())


# ==========================================
# 6. SELECT FEATURES
# ==========================================

# HTTPS and subdomain count are excluded because
# the dataset audit showed strong label imbalance
# associated with these patterns.

FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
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
    "SpacialCharRatioInURL"
]

X = X_all[FEATURES]

print("Selected features:", len(FEATURES))


# ==========================================
# 7. DOMAIN-BASED EVALUATION
# ==========================================

print("\nPerforming domain-based evaluation...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_domains = set(groups.iloc[train_indices])
test_domains = set(groups.iloc[test_indices])

common_domains = train_domains.intersection(test_domains)

print("\n========== SPLIT DETAILS ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training domains:", len(train_domains))
print("Testing domains:", len(test_domains))
print("Common domains:", len(common_domains))

if common_domains:
    raise RuntimeError("Domain leakage detected!")


# ==========================================
# 8. TRAIN EVALUATION MODEL
# ==========================================

print("\nTraining evaluation model...")

evaluation_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1
)

evaluation_model.fit(X_train, y_train)

predictions = evaluation_model.predict(X_test)


# ==========================================
# 9. EVALUATION RESULTS
# ==========================================

print("\n========== DOMAIN-BASED RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )
)

false_positives = cm[1][0]
true_negatives = cm[1][1]

false_positive_rate = (
    false_positives / (false_positives + true_negatives)
    if (false_positives + true_negatives) > 0
    else 0
)

print(
    "False Positive Rate:",
    round(false_positive_rate * 100, 2),
    "%"
)


# ==========================================
# 10. BACKUP OLD MODEL
# ==========================================

print("\nChecking old model backup...")

backup_model = MODEL_PATH + ".backup"
backup_features = FEATURE_PATH + ".backup"

if os.path.exists(MODEL_PATH) and not os.path.exists(backup_model):
    shutil.copy2(MODEL_PATH, backup_model)
    print("Old model backup created.")

if os.path.exists(FEATURE_PATH) and not os.path.exists(backup_features):
    shutil.copy2(FEATURE_PATH, backup_features)
    print("Old feature backup created.")


# ==========================================
# 11. TRAIN FINAL MODEL ON FULL DATASET
# ==========================================

print("\nTraining final model on complete dataset...")

final_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1
)

final_model.fit(X, y)


# ==========================================
# 12. SAVE MODEL
# ==========================================

joblib.dump(final_model, MODEL_PATH)
joblib.dump(FEATURES, FEATURE_PATH)

print("\n========== TRAINING COMPLETED ==========")

print("Model saved:", MODEL_PATH)
print("Features saved:", FEATURE_PATH)

print("\nFinal feature count:", len(FEATURES))

print("\nTop 10 feature importance:")

importance = pd.Series(
    final_model.feature_importances_,
    index=FEATURES
).sort_values(ascending=False)

print(importance.head(10))

print("\nIMPORTANT:")
print("Domain-based results are from the held-out test fold.")
print("Final model is trained on the complete dataset.")
print("Dataset bias may still affect real-world predictions.")
print("A URL prediction is not proof that a website is safe or malicious.")
