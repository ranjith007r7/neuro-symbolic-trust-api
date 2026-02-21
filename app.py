# app.py

from fastapi import FastAPI
from pydantic import BaseModel
from mi_engine import compute_mi
from cti_engine import compute_cti
from fusion_engine import fuse

app = FastAPI(title="Neuro-Symbolic Trust API")


# -----------------------------
# Request Schema
# -----------------------------
class VideoRequest(BaseModel):
    title: str
    description: str = ""
    comments: list[str] = []
    views: int = 0
    likes: int = 0


# -----------------------------
# Confidence Logic
# -----------------------------
def compute_confidence(comments):
    n = len(comments)

    if n < 5:
        return 40
    elif n < 20:
        return 70
    else:
        return 90


# -----------------------------
# Main Endpoint
# -----------------------------
@app.post("/analyze")
def analyze_video(data: VideoRequest):

    mi_score = compute_mi(data.title, data.description)
    cti_score = compute_cti(data.comments, data.views, data.likes)
    verdict = fuse(mi_score, cti_score)
    confidence = compute_confidence(data.comments)

    return {
        "mi_score": mi_score,
        "cti_score": cti_score,
        "verdict": verdict,
        "confidence": confidence
    }