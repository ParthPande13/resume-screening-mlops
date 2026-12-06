from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

RESUME = (
    "Skills: Python, pandas, numpy, scikit-learn, machine learning, regression, "
    "classification, SQL, data visualization, TensorFlow. Built predictive models "
    "and deployed them for business analytics."
)
JD = "We need a data scientist with Python, machine learning, deep learning, NLP, Spark and AWS experience."


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid_resume():
    r = client.post("/predict", json={"resume_text": RESUME})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("confident", "uncertain")
    assert len(body["top_3"]) == 3
    assert 0 <= body["confidence"] <= 1


def test_predict_empty_text_rejected():
    r = client.post("/predict", json={"resume_text": ""})
    assert r.status_code == 422


def test_predict_missing_field_rejected():
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_match_valid():
    r = client.post("/match", json={"resume_text": RESUME, "job_description": JD})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["match_score"] <= 100
    assert isinstance(body["missing_keywords"], list)


def test_match_identical_text_scores_high():
    r = client.post("/match", json={"resume_text": RESUME, "job_description": RESUME})
    assert r.json()["match_score"] > 99
