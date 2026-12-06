from pathlib import Path

import joblib
import pytest

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_has_25_classes(model):
    assert len(model.classes_) == 25


def test_probabilities_sum_to_one(model):
    probs = model.predict_proba(["python pandas machine learning regression sql"])[0]
    assert abs(probs.sum() - 1.0) < 1e-6


def test_prediction_is_known_class(model):
    pred = model.predict(["python pandas machine learning regression sql"])[0]
    assert pred in model.classes_
