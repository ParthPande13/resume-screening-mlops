import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.train import DATA_PATH, build_pipeline

df = pd.read_csv(DATA_PATH).drop_duplicates(subset="Resume").reset_index(drop=True)
X, y = df["Resume"], df["Category"]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
probs = cross_val_predict(build_pipeline(C=1.0), X, y, cv=cv, method="predict_proba")

classes = np.unique(y)
pred = classes[probs.argmax(axis=1)]
sorted_probs = np.sort(probs, axis=1)
ratio = sorted_probs[:, -1] / sorted_probs[:, -2]
correct = pred == y.values

print("Median top1/top2 ratio, correct:", round(float(np.median(ratio[correct])), 2))
print("Median top1/top2 ratio, wrong  :", round(float(np.median(ratio[~correct])), 2))
print()
for t in [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]:
    answered = ratio >= t
    acc = correct[answered].mean() if answered.any() else float("nan")
    print(f"ratio >= {t:.1f}: answers {answered.mean():.0%} of resumes, accuracy on those = {acc:.0%}")