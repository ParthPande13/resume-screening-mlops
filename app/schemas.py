from pydantic import BaseModel, Field


class ResumeRequest(BaseModel):
    resume_text: str = Field(..., min_length=50, max_length=20000)


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=50, max_length=20000)
    job_description: str = Field(..., min_length=30, max_length=20000)


class CategoryScore(BaseModel):
    category: str
    confidence: float


class PredictResponse(BaseModel):
    category: str
    confidence: float
    status: str
    top_3: list[CategoryScore]


class MatchResponse(BaseModel):
    match_score: float
    missing_keywords: list[str]