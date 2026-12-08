import json
import re
import time
import emoji
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from src.config import MODEL_NAME, MODELS_DIR, MAX_LENGTH, LABEL_NAMES_RU


class SentimentPredictor:
    def __init__(self, model_dir=MODELS_DIR / "lora_v2"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
        peft_model = PeftModel.from_pretrained(base_model, str(model_dir))
        self.model = peft_model.merge_and_unload().to(self.device)
        self.model.eval()

        mult_path = model_dir / "class_multipliers.json"
        if mult_path.exists():
            with open(mult_path, "r", encoding="utf-8") as f:
                self.multipliers = np.array(json.load(f)["multipliers"], dtype=np.float32)
        else:
            self.multipliers = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    @staticmethod
    def preprocess(text: str) -> str:
        text = re.sub(r"\s+", " ", text.strip())
        text = emoji.demojize(text, delimiters=(" [", "] "), language="ru")
        text = text.replace("_", " ")
        return re.sub(r"\s+", " ", text).strip()

    def inspect_tokens(self, raw_text: str) -> dict:
        unk_id = self.tokenizer.unk_token_id
        raw_ids = self.tokenizer(raw_text, add_special_tokens=False)["input_ids"]
        raw_tokens = self.tokenizer.convert_ids_to_tokens(raw_ids)

        clean_text = self.preprocess(raw_text)
        clean_ids = self.tokenizer(clean_text, add_special_tokens=False)["input_ids"]
        clean_tokens = self.tokenizer.convert_ids_to_tokens(clean_ids)

        return {
            "clean_text": clean_text,
            "raw_tokens": raw_tokens,
            "raw_unk_count": raw_ids.count(unk_id),
            "clean_tokens": clean_tokens,
            "clean_unk_count": clean_ids.count(unk_id),
        }

    def predict(self, raw_text: str) -> dict:
        t0 = time.perf_counter()
        clean_text = self.preprocess(raw_text)

        enc = self.tokenizer(
            clean_text,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        scaled_probs = probs * self.multipliers
        scaled_probs = scaled_probs / scaled_probs.sum()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred_id = int(np.argmax(scaled_probs))

        return {
            "text": raw_text,
            "preprocessed_text": clean_text,
            "label_id": pred_id,
            "label": LABEL_NAMES_RU[pred_id],
            "confidence": round(float(scaled_probs[pred_id]), 4),
            "probabilities": {
                LABEL_NAMES_RU[0]: round(float(scaled_probs[0]), 4),
                LABEL_NAMES_RU[1]: round(float(scaled_probs[1]), 4),
                LABEL_NAMES_RU[2]: round(float(scaled_probs[2]), 4),
            },
            "latency_ms": latency_ms,
        }
