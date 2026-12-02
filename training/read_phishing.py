import pandas as pd

file_path = "datasets/Balanced_Dataset.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset information:")
print(df.info())
print("\nLabel counts:")
print(df["label"].value_counts())

print("\nUnique labels:")
print(df["label"].unique())