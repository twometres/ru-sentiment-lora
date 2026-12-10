from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from src.inference import SentimentPredictor

app = FastAPI(
    title="Context-Aware Russian Sentiment & Sarcasm API",
    version="3.0.0",
)

predictor = SentimentPredictor()
STATIC_DIR = Path(__file__).parent / "static"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    context: str | None = Field(default=None, max_length=1000)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": "rubert-tiny2-lora-context"}


@app.post("/predict")
def predict(req: PredictRequest):
    return predictor.predict(req.text, product_context=req.context)


@app.post("/predict_batch")
def predict_batch(req: BatchPredictRequest):
    return {"results": [predictor.predict(t) for t in req.texts]}