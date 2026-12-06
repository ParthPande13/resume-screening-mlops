import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.train import DATA_PATH, build_pipeline

df = pd.read_csv(DATA_PATH).drop_duplicates(subset="Resume").reset_index(drop=True)
X, y = df["Resume"], df["Category"]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
probs = cross_val_predict(build_pipeline(), X, y, cv=cv, method="predict_proba")

classes = np.unique(y)
pred = classes[probs.argmax(axis=1)]
conf = probs.max(axis=1)
correct = pred == y.values

print("Median confidence, correct predictions:", round(float(np.median(conf[correct])), 3))
print("Median confidence, wrong predictions  :", round(float(np.median(conf[~correct])), 3))
print()
for t in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
    answered = conf >= t
    acc = correct[answered].mean() if answered.any() else float("nan")
    print(f"threshold {t:.2f}: answers {answered.mean():.0%} of resumes, accuracy on those = {acc:.0%}")