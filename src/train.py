import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    LABEL2ID,
    ID2LABEL,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE_FULL,
    LEARNING_RATE_LORA,
)


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_per_class = f1_score(labels, preds, average=None)
    rec_neg = recall_score(labels, preds, average=None)[0]
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_neg": float(f1_per_class[0]),
        "f1_neu": float(f1_per_class[1]),
        "f1_pos": float(f1_per_class[2]),
        "recall_neg": float(rec_neg),
    }


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def train_experiment(mode: str, train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int):
    print(f"\n{'=' * 70}\nЗапуск эксперимента: {mode.upper()}\n{'=' * 70}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Для baseline используем сырой текст без demojize и обучаем только голову (frozen backbone)
    # Для lora используем нормализованный текст с demojize + LoRA-адаптеры
    text_col = "text_raw_clean" if mode == "baseline" else "text"

    train_ds = SentimentDataset(train_df[text_col].tolist(), train_df["label"].tolist(), tokenizer, MAX_LENGTH)
    val_ds = SentimentDataset(val_df[text_col].tolist(), val_df["label"].tolist(), tokenizer, MAX_LENGTH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    if mode == "baseline":
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        lr = 1e-3
    elif mode == "lora":
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, lora_config)
        lr = LEARNING_RATE_LORA
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    total_params, trainable_params = count_parameters(model)
    print(f"Всего параметров: {total_params:,} | Обучаемых: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    out_dir = MODELS_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=RANDOM_SEED,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    train_seconds = time.time() - start_time

    # Сохраняем модель/адаптер и историю логов для графиков
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "mode": mode,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100 * trainable_params / total_params, 4),
        "train_seconds": round(train_seconds, 2),
        "log_history": trainer.state.log_history,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Обучение {mode} завершено за {train_seconds:.1f} сек. Сохранено в {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-train", type=int, default=30000, help="Ограничение train для быстрого прогона на CPU")
    args = parser.parse_args()

    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")

    if args.max_train < len(train_df):
        train_df = train_df.sample(n=args.max_train, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"Используется подвыборка train: {len(train_df)} строк")

    train_experiment("baseline", train_df, val_df, epochs=args.epochs)
    train_experiment("lora", train_df, val_df, epochs=args.epochs)


if __name__ == "__main__":
    main()
