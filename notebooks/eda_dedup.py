import pandas as pd

df = pd.read_csv("data/resumes.csv")

df_clean = df.drop_duplicates(subset="Resume").reset_index(drop=True)

print("Before:", df.shape)
print("After :", df_clean.shape)
print()
print(df_clean["Category"].value_counts())
print()
print("Classes with fewer than 2 samples:")
print(df_clean["Category"].value_counts()[lambda s: s < 2])