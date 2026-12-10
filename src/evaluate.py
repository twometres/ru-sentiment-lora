import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
from src.config import LABEL_NAMES_RU, MODEL_NAME, MODELS_DIR, PROCESSED_DATA_DIR


def load_model(model_dir, device):
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    adapter_cfg = model_dir / "adapter_config.json"
    if adapter_cfg.exists():
        base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
        model = PeftModel.from_pretrained(base, str(model_dir)).merge_and_unload()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    return model.to(device).eval(), tok


def predict_probs(model, tok, texts, device, batch_size=64, max_length=192):
    all_probs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(
                texts[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.vstack(all_probs), elapsed_ms / max(len(texts), 1)


def calibrate(probs, labels):
    best_f1 = 0.0
    best_mult = [1.0, 1.0, 1.0]
    for m0 in np.linspace(0.85, 1.35, 11):
        for m1 in np.linspace(0.60, 1.00, 9):
            for m2 in np.linspace(0.85, 1.35, 11):
                mult = np.array([m0, m1, m2], dtype=np.float32)
                score = f1_score(labels, np.argmax(probs * mult, axis=-1), average="macro")
                if score > best_f1:
                    best_f1 = score
                    best_mult = [round(float(m0), 4), round(float(m1), 4), round(float(m2), 4)]
    return best_mult, best_f1


def main():
    parser = argparse.ArgumentParser(description="Оценка и калибровка модели анализа тональности")
    parser.add_argument("--model-dir", type=str, default=str(MODELS_DIR / "rubert_base_lora"))
    parser.add_argument("--calibrate", action="store_true", help="Подобрать множители классов на val.parquet")
    args = parser.parse_args()

    model_dir = MODELS_DIR / args.model_dir if not (MODELS_DIR.parent / args.model_dir).exists() else (MODELS_DIR.parent / args.model_dir)
    if not model_dir.exists():
        from pathlib import Path
        model_dir = Path(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для оценки: {device} | Модель: {model_dir}")
    model, tok = load_model(model_dir, device)

    if args.calibrate:
        val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
        val_probs, _ = predict_probs(model, tok, val_df["text"].tolist(), device)
        mult, val_f1 = calibrate(val_probs, val_df["label"].to_numpy())
        with open(model_dir / "class_multipliers.json", "w", encoding="utf-8") as f:
            json.dump({"multipliers": mult, "val_macro_f1": round(val_f1, 4)}, f, indent=2)
        print(f"Калибровка завершена: multipliers={mult} -> Val Macro F1={val_f1:.4f}")

    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    probs, ms_per_sample = predict_probs(model, tok, test_df["text"].tolist(), device)

    mult_path = model_dir / "class_multipliers.json"
    if mult_path.exists():
        with open(mult_path, "r", encoding="utf-8") as f:
            mult = np.array(json.load(f)["multipliers"], dtype=np.float32)
        probs = (probs * mult) / (probs * mult).sum(axis=-1, keepdims=True)

    labels = test_df["label"].to_numpy()
    preds = np.argmax(probs, axis=-1)
    target_names = [LABEL_NAMES_RU[i] for i in range(3)]

    print(f"\n=== TEST METRICS ({model_dir.name}) ===")
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
    print(f"Macro F1: {f1_score(labels, preds, average='macro'):.4f}")
    print(classification_report(labels, preds, target_names=target_names, digits=4))
    print(f"Batch latency: {ms_per_sample:.2f} ms/sample")


if __name__ == "__main__":
    main()