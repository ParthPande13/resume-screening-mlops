import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

DATA_PATH = "data/resumes.csv"
MODEL_PATH = "models/model.pkl"


def build_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            C = C,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates(subset="Resume").reset_index(drop=True)
    X, y = df["Resume"], df["Category"]
    print(f"Training on {len(df)} unique resumes, {y.nunique()} classes")

    # Honest evaluation: every resume is predicted while held out
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    y_pred = cross_val_predict(build_pipeline(), X, y, cv=cv)

    print("\nCross-validated accuracy:", round(accuracy_score(y, y_pred), 3))
    print("Cross-validated macro F1:", round(f1_score(y, y_pred, average="macro"), 3))
    print("\n", classification_report(y, y_pred, zero_division=0))

    # Final model: fit on all data and save
    model = build_pipeline()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()