from collections import Counter

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.train import DATA_PATH, build_pipeline

df = pd.read_csv(DATA_PATH).drop_duplicates(subset="Resume").reset_index(drop=True)
X, y = df["Resume"], df["Category"]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
y_pred = cross_val_predict(build_pipeline(), X, y, cv=cv)

errors = Counter((t, p) for t, p in zip(y, y_pred) if t != p)

print("True label -> Predicted label : count")
for (t, p), n in errors.most_common():
    print(f"{t} -> {p} : {n}")