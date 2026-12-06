import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.train import DATA_PATH, build_pipeline

df = pd.read_csv(DATA_PATH).drop_duplicates(subset="Resume").reset_index(drop=True)
X, y = df["Resume"], df["Category"]
classes = np.unique(y)

print("C     acc    macroF1  median_conf(correct)  median_conf(wrong)")
for C in [1, 10, 50, 100, 500]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    probs = cross_val_predict(build_pipeline(C=C), X, y, cv=cv, method="predict_proba")
    pred = classes[probs.argmax(axis=1)]
    conf = probs.max(axis=1)
    correct = pred == y.values
    print(
        f"{C:<5} {accuracy_score(y, pred):.3f}  {f1_score(y, pred, average='macro'):.3f}    "
        f"{np.median(conf[correct]):.3f}                 {np.median(conf[~correct]):.3f}"
    )