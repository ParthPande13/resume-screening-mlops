from pathlib import Path

import joblib
from fastapi import FastAPI
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import (
    CategoryScore,
    MatchRequest,
    MatchResponse,
    PredictResponse,
    ResumeRequest,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"
MIN_RATIO = 1.1  # top1/top2 probability ratio, chosen from cross-validation

# Loaded once when the server starts, not on every request
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Resume Screening API",
    description="Predicts a resume's job category and scores its match to a job description.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "num_classes": len(model.classes_)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: ResumeRequest):
    probs = model.predict_proba([req.resume_text])[0]
    top_idx = probs.argsort()[::-1][:3]
    top_3 = [
        CategoryScore(category=str(model.classes_[i]), confidence=round(float(probs[i]), 3))
        for i in top_idx
    ]
    best = top_3[0]
    ratio = probs[top_idx[0]] / probs[top_idx[1]]
    status = "confident" if ratio >= MIN_RATIO else "uncertain"
    return PredictResponse(
        category=best.category,
        confidence=best.confidence,
        status=status,
        top_3=top_3,
    )


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest):
    tfidf = model.named_steps["tfidf"]
    vecs = tfidf.transform([req.resume_text, req.job_description])

    score = float(cosine_similarity(vecs[0], vecs[1])[0][0])

    resume_vec = vecs[0].toarray()[0]
    jd_vec = vecs[1].toarray()[0]
    terms = tfidf.get_feature_names_out()

    # Highest-weighted JD terms that are absent from the resume
    missing = [
        str(terms[i])
        for i in jd_vec.argsort()[::-1]
        if jd_vec[i] > 0 and resume_vec[i] == 0
    ][:10]

    return MatchResponse(match_score=round(score * 100, 1), missing_keywords=missing)