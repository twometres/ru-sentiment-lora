from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.inference import SentimentPredictor

app = FastAPI(
    title="RU Sentiment Analysis API (rubert-tiny2 + LoRA)",
    description="REST API для классификации тональности русскоязычных отзывов с поддержкой эмодзи и сленга.",
    version="1.0.0",
)

predictor = SentimentPredictor()


class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, example="Товар огонь 🔥 доставка пушка, рекомендую!")


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_items=1, max_items=100)


@app.get("/health")
def health_check():
    return {"status": "ok", "model": "rubert-tiny2-lora"}


@app.post("/predict")
def predict_sentiment(req: ReviewRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Пустой текст отзыва")
    result = predictor.predict(req.text)
    result["tokenization"] = predictor.inspect_tokens(req.text)
    return result


@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    return {"results": [predictor.predict(t) for t in req.texts]}
