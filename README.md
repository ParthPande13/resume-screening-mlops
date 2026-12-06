# Resume Screening API

An end-to-end ML + MLOps project. It predicts the job category of a resume and scores how well a resume matches a job description, served through a FastAPI service with automated tests, Docker, CI/CD, and cloud deployment.

**Live API:** https://resume-screening-mlops.onrender.com/docs
**Repository:** https://github.com/ParthPande13/resume-screening-mlops

> The service runs on Render's free tier, so it sleeps after about 15 minutes of inactivity. The first request after that can take 30 to 60 seconds (cold start).

---

## What it does

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service status and number of known categories |
| `/predict` | POST | Predicts the job category of a resume (top 3 with probabilities) and flags uncertain predictions |
| `/match` | POST | Cosine-similarity match score (0-100) between a resume and a job description, plus important job description keywords missing from the resume |

Input is validated with Pydantic. Bad input returns a clear `422` error instead of crashing.

---

## Architecture

```
Resume text -> clean_text -> TF-IDF (1-2 grams) -> Logistic Regression -> category + top 3
Resume + JD -> TF-IDF vectors -> cosine similarity -> match score + missing keywords

FastAPI app -> Pytest -> Docker image -> GitHub Actions (test + build) -> Render (auto-deploy)
```

The cleaning step lives inside the scikit-learn `Pipeline`, so training and serving always apply identical preprocessing. The model is loaded once at server startup, not on every request.

---

## Dataset and honest evaluation

- Source: Kaggle "Resume Dataset" (962 resumes, 25 job categories).
- **796 of the 962 resumes were exact duplicates.** Only **166 are unique.** Most public notebooks report about 99% accuracy because copies of the same resume land in both train and test.
- I deduplicated **before** evaluating, and used **stratified 3-fold cross-validation** (the smallest class has only 3 unique resumes, so 5 folds was not possible).

| Metric (cross-validated, 166 unique resumes) | Score |
|---|---|
| Accuracy | 90.4% |
| Macro F1 | 0.873 |

### Where the model struggles

An error analysis (`src/analyze_errors.py`) showed that mistakes cluster in small classes and overlapping IT roles:
- Web Designing (4 resumes) scored 0.00 F1. Its resumes were predicted as Java Developer and DotNet Developer.
- Testing and DevOps have lower recall (0.43 and 0.57), and their errors spread across several classes.

I have not verified every reason behind these errors, so I treat the explanations as hypotheses.

### Uncertainty handling

The raw top probability was not useful as a confidence signal (median 0.055 for correct vs 0.051 for wrong predictions, with 25 classes). I tried a higher regularization strength `C` to sharpen the probabilities, but accuracy dropped from 0.904 to about 0.82-0.84, so I kept `C=1`.

Instead, `/predict` uses the **ratio of the top probability to the second-best**. On cross-validated predictions:

| Ratio cutoff | Share of resumes answered | Accuracy on those |
|---|---|---|
| none | 100% | 90% |
| 1.1 (used) | 73% | 96% |
| 1.2 | 51% | 99% |

Predictions below the cutoff are returned with `"status": "uncertain"`. The cutoff was chosen on the same 166 resumes, so these numbers are estimates, not guarantees.

---

## Tech stack

Python 3.11, pandas, scikit-learn, FastAPI, Pydantic, Uvicorn, Pytest, Docker, GitHub Actions, Render.

---

## Project structure

```
app/            FastAPI app (main.py) and Pydantic schemas (schemas.py)
src/            preprocess.py, train.py, error analysis and calibration scripts
tests/          Pytest tests for preprocessing, the saved model, and the API
models/         model.pkl (saved scikit-learn pipeline)
data/           resumes.csv
notebooks/      EDA scripts
.github/workflows/ci.yml   CI pipeline
Dockerfile
requirements.txt           pinned versions
```

---

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python -m src.train            # retrain and save models/model.pkl
python -m pytest -v            # run tests
uvicorn app.main:app --reload  # open http://127.0.0.1:8000/docs
```

## Run with Docker

```bash
docker build -t resume-screening .
docker run -p 8000:8000 resume-screening
docker run --rm resume-screening python -m pytest -v   # tests inside the container
```

---

## Example request

```bash
curl -X POST https://resume-screening-mlops.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "Skills: Python, pandas, numpy, scikit-learn, machine learning, regression, classification, SQL, data visualization, TensorFlow. Built predictive models and deployed them for business analytics."}'
```

---

## CI/CD

On every push or pull request to `main`, GitHub Actions:
1. Installs the pinned dependencies on a fresh Ubuntu runner
2. Runs the Pytest suite
3. Builds the Docker image
4. Runs the tests again inside the container

Render is connected to the `main` branch and redeploys automatically on every push.

Dependencies are pinned because a model pickled with one scikit-learn version can fail or behave differently under another.

---

## Screenshots

| Proof | Image |
|---|---|
| Live Swagger UI (`/predict`, 200) | ![predict](docs/live_predict.png) |
| Live Swagger UI (`/match`, 200) | ![match](docs/live_match.png) |
| Live validation error (422) | ![422](docs/live_422.png) |
| GitHub Actions run (green) | ![actions](docs/github_actions.png) |
| Docker build | ![build](docs/docker_build.png) |
| Pytest inside the container (12 passed) | ![tests](docs/docker_tests.png) |

---

## Limitations and future work

- Only 166 unique resumes, so small classes are unreliable and scores are estimates.
- TF-IDF matches exact words and misses synonyms ("ML" vs "machine learning"). Sentence embeddings are the natural upgrade.
- The cleaning step drops digits and symbols, so tokens like `c++`, `c#` and `.net` are lost.
- `/match` only knows vocabulary seen in the training resumes.
- No authentication, rate limiting, or fairness audit. This is a decision-support demo, not a system for automatically rejecting candidates.
- Plain-text input only (no PDF parsing yet).
