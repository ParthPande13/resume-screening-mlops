import pandas as pd

df = pd.read_csv("data/resumes.csv")

print(df.shape)
print(df.columns.tolist())
print(df.isnull().sum())

print(df["Category"].value_counts())

print("Duplicate resumes:", df.duplicated(subset="Resume").sum())

df["word_count"] = df["Resume"].str.split().str.len()
print(df["word_count"].describe())