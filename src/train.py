import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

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
            max_length=max_len,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


class WeightedSmoothingTrainer(Trainer):
    def __init__(self, class_weights=None, label_smoothing: float = 0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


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


def train_experiment(mode: str, train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int, lora_r: int = 32, max_len: int = MAX_LENGTH):
    print(f"\n{'=' * 75}\nЗапуск эксперимента: {mode.upper()} (r={lora_r}, max_len={max_len}, train={len(train_df)})\n{'=' * 75}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    text_col = "text_raw_clean" if mode == "baseline" else "text"

    train_ds = SentimentDataset(train_df[text_col].tolist(), train_df["label"].tolist(), tokenizer, max_len)
    val_ds = SentimentDataset(val_df[text_col].tolist(), val_df["label"].tolist(), tokenizer, max_len)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    class_weights = None
    label_smoothing = 0.0

    if mode == "baseline":
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        lr = 1e-3
    elif mode in {"lora", "lora_large"}:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.1,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, lora_config)
        lr = LEARNING_RATE_LORA
    elif mode == "lora_v2":
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier", "pooler"],
        )
        model = get_peft_model(model, lora_config)
        lr = 4e-4
        # Сглаженные веса классов (корень из обратных частот, чтобы не перекосить precision)
        raw_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1, 2]),
            y=train_df["label"].to_numpy(),
        )
        smooth_weights = np.sqrt(raw_weights)
        class_weights = torch.tensor(smooth_weights, dtype=torch.float32)
        label_smoothing = 0.1
        print(f"Веса классов (sqrt balanced): {smooth_weights.round(3)} | Label smoothing: {label_smoothing}")
    elif mode == "full_ft":
        for param in model.parameters():
            param.requires_grad = True
        lr = LEARNING_RATE_FULL
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    total_params, trainable_params = count_parameters(model)
    print(f"Всего параметров: {total_params:,} | Обучаемых: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    out_dir = MODELS_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE * 2 if torch.cuda.is_available() else BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 4,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.06,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=250,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=RANDOM_SEED,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = WeightedSmoothingTrainer(
        class_weights=class_weights,
        label_smoothing=label_smoothing,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    train_seconds = time.time() - start_time

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "mode": mode,
        "lora_r": lora_r if "lora" in mode else None,
        "max_len": max_len,
        "train_samples": len(train_df),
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
    parser.add_argument("--mode", type=str, default="lora_v2", choices=["all", "baseline", "lora", "lora_large", "lora_v2", "full_ft"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=300000)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")

    if args.max_train < len(train_df):
        train_df = train_df.sample(n=args.max_train, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"Используется подвыборка train: {len(train_df)} строк")

    train_experiment(args.mode, train_df, val_df, epochs=args.epochs, lora_r=args.lora_r, max_len=args.max_len)


if __name__ == "__main__":
    main()
