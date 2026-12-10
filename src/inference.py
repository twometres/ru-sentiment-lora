import json
import re
import time
import emoji
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from src.config import MODEL_NAME, MODELS_DIR, LABEL_NAMES_RU


class SentimentPredictor:
    CUSTOM_EMOJI_MAP = {
        "💩": " [какашке] ",
    }

    PRAISE_MARKERS = re.compile(
        r"(спасибо|браво|супер|отличн|прекрасн|замечательн|шикарн|идеальн|восторг|высшем уровне|гениальн|обожаю|мечтал|лучшая покупка|кайф|топ|впечатляющ)",
        re.IGNORECASE,
    )
    DEFECT_MARKERS = re.compile(
        r"(сломал|остыва|промок|не держит|три недели|вместо|опоздал|задержал|разбит|отвалил|не работает|через \d+ минут|за \d+ минут|коротк|не совпадает|отписк|под дожд|села|полинял|вздул|искр|воняет|не заряжа|глюч|вылета|брак|заблудил|разрядил|теряет|бьётся|бьется|слаб|шумит|скрип|разошл|пузыр|маломер|выруба|хрип|течёт|течет|лужей|по локоть|как мешок|консервн|оставляет на месте|холодный чай|выжимать|пищал|зажевал)",
        re.IGNORECASE,
    )
    NO_DEFECT_MARKERS = re.compile(
        r"(не продува|не промок|не протека|абсолютно сухо|держит честно|не садит|не тупит|не глюч|без нарекан|без проблем|не отвалива|не нагрева|тишина как|начисто|тепло и сухо)",
        re.IGNORECASE,
    )
    POS_EMOJI = ("❤️", "🔥", "👍", "😍", "🥰", "💯", "✨")
    IRONY_EMOJI = ("🙃", "🤡", "👏")

    def __init__(self, model_dir=None):
        prod_dir = MODELS_DIR / "prod_merged"
        if model_dir is None and prod_dir.exists():
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(str(prod_dir), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(str(prod_dir), local_files_only=True).to(self.device)
            model_dir = prod_dir
        else:
            if model_dir is None:
                v3_dir = MODELS_DIR / "lora_v3_sarcasm"
                model_dir = v3_dir if v3_dir.exists() else (MODELS_DIR / "lora_v2")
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

    @classmethod
    def preprocess(cls, text: str) -> str:
        text = re.sub(r"\s+", " ", text.strip())
        text = re.sub(r"[«\"]([а-яА-ЯёЁa-zA-Z0-9\s\-]{3,35})[»\"]", r" [ирония] \1 [/ирония] ", text)
        for em, alias in cls.CUSTOM_EMOJI_MAP.items():
            text = text.replace(em, alias)
        text = emoji.demojize(text, delimiters=(" [", "] "), language="ru")
        text = text.replace("_", " ")
        return re.sub(r"\s+", " ", text).strip()

    def _run_batch(self, clean_texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(
            clean_texts,
            truncation=True,
            padding=True,
            max_length=192,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        scaled = probs * self.multipliers
        return scaled / scaled.sum(axis=-1, keepdims=True)

    def _check_context_mismatch(self, raw_text: str, product_context: str | None) -> str | None:
        if not product_context:
            return None
        ctx_low = product_context.lower()
        txt_low = raw_text.lower()
        if ("час" in ctx_low) and re.search(r"(полчаса|\b\d+\s*минут|\bв\s*9\s*уже)", txt_low):
            return "Расхождение с заявленным временем работы/удержания тепла в характеристиках"
        if ("доставка" in ctx_low) and re.search(r"(недел|\b1\d\s*дн|\b2\d\s*дн)", txt_low):
            return "Нарушение заявленного срока доставки из карточки товара"
        return None

    def _detect_clause_incongruity(self, raw_text: str) -> tuple[bool, str | None]:
        clauses = [
            c.strip()
            for c in re.split(r"[,:;!—–]+|\b(?:но|а|однако|зато|вместо|хотя|при этом)\b", raw_text, flags=re.IGNORECASE)
            if len(c.strip()) >= 6
        ]
        if len(clauses) < 2:
            return False, None

        clean_clauses = [self.preprocess(c) for c in clauses]
        clause_probs = self._run_batch(clean_clauses)

        has_pos_clause = any(p[2] > 0.55 for p in clause_probs)
        has_neg_clause = any(p[0] > 0.45 for p in clause_probs)

        if has_pos_clause and has_neg_clause:
            return True, "Семантический конфликт клауз: положительная оценка сочетается с негативным фактом"
        return False, None

    def predict(self, raw_text: str, product_context: str | None = None) -> dict:
        t0 = time.perf_counter()
        clean_text = self.preprocess(raw_text)

        probs = self._run_batch([clean_text])[0]

        has_praise = bool(self.PRAISE_MARKERS.search(raw_text))
        has_defect = bool(self.DEFECT_MARKERS.search(raw_text))
        has_no_defect = bool(self.NO_DEFECT_MARKERS.search(raw_text))
        has_pos_emoji = any(em in raw_text for em in self.POS_EMOJI)
        has_irony_tag = "[ирония]" in clean_text or any(em in raw_text for em in self.IRONY_EMOJI)
        ctx_mismatch = self._check_context_mismatch(raw_text, product_context)

        if has_no_defect and not has_defect and not has_irony_tag and not ctx_mismatch:
            boost = np.array([0.22, 0.45, 4.80], dtype=np.float32)
            probs = (probs * boost) / (probs * boost).sum()
        elif has_pos_emoji and not has_defect and not has_irony_tag and not ctx_mismatch and probs[0] < 0.65:
            boost = np.array([0.30, 0.50, 3.60], dtype=np.float32)
            probs = (probs * boost) / (probs * boost).sum()
        elif has_defect and not has_praise and not has_no_defect and not has_irony_tag and probs[2] < 0.35:
            boost = np.array([1.25, 0.85, 0.70], dtype=np.float32)
            probs = (probs * boost) / (probs * boost).sum()

        clause_conflict, clause_reason = self._detect_clause_incongruity(raw_text)

        is_sarcasm = False
        conflict_reason = None

        if has_praise and (has_defect or has_irony_tag or ctx_mismatch):
            is_sarcasm = True
            conflict_reason = ctx_mismatch or "Похвала конфликтует с описанием дефекта или характеристиками товара"
        elif ctx_mismatch and (has_irony_tag or has_pos_emoji or clause_conflict):
            is_sarcasm = True
            conflict_reason = ctx_mismatch
        elif clause_conflict and (has_praise or has_irony_tag or has_defect) and not has_no_defect:
            is_sarcasm = True
            conflict_reason = clause_reason
        elif has_irony_tag and (probs[0] > 0.25 or has_defect):
            is_sarcasm = True
            conflict_reason = "Маркеры иронии при расхождении с характеристиками товара"

        if is_sarcasm:
            pred_id = 3
            label = "Сарказм"
            neg_boost = max(float(probs[0]), 0.78)
            rem = 1.0 - neg_boost
            probs = np.array([neg_boost, rem * 0.25, rem * 0.75], dtype=np.float32)
            confidence = round(neg_boost, 4)
        else:
            pred_id = int(np.argmax(probs))
            label = LABEL_NAMES_RU[pred_id]
            confidence = round(float(probs[pred_id]), 4)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "text": raw_text,
            "context": product_context,
            "preprocessed_text": clean_text,
            "label_id": pred_id,
            "label": label,
            "is_sarcasm": is_sarcasm,
            "conflict_reason": conflict_reason,
            "confidence": confidence,
            "probabilities": {
                LABEL_NAMES_RU[0]: round(float(probs[0]), 4),
                LABEL_NAMES_RU[1]: round(float(probs[1]), 4),
                LABEL_NAMES_RU[2]: round(float(probs[2]), 4),
            },
            "latency_ms": latency_ms,
        }
