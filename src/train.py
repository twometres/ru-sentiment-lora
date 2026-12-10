import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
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
)


class DistillationSentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int, teacher_logits: np.ndarray | None = None):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_len)
        self.lengths = [len(ids) for ids in self.encodings["input_ids"]]
        self.labels = labels
        self.teacher_logits = teacher_logits

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }
        if self.teacher_logits is not None:
            item["teacher_logits"] = self.teacher_logits[idx]
        return item


class DistillationDataCollator(DataCollatorWithPadding):
    def __call__(self, features):
        teacher_logits = [f.pop("teacher_logits") for f in features if "teacher_logits" in f]
        batch = super().__call__(features)
        if teacher_logits:
            batch["teacher_logits"] = torch.tensor(np.array(teacher_logits), dtype=torch.float32)
        return batch


class FocalDistillationTrainer(Trainer):
    def __init__(self, class_weights=None, gamma: float = 2.0, kd_alpha: float = 0.5, temperature: float = 2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.gamma = gamma
        self.kd_alpha = kd_alpha
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        teacher_logits = inputs.pop("teacher_logits", None)
        outputs = model(**inputs)
        logits = outputs.get("logits")

        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        ce_loss = F.cross_entropy(logits, labels, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, labels, reduction="none"))
        focal_loss = (((1.0 - pt) ** self.gamma) * ce_loss).mean()

        if teacher_logits is not None:
            teacher_logits = teacher_logits.to(logits.device)
            T = self.temperature
            kd_loss = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(teacher_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = (1.0 - self.kd_alpha) * focal_loss + self.kd_alpha * kd_loss
        else:
            loss = focal_loss

        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1_per_class = f1_score(labels, preds, average=None)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_neg": float(f1_per_class[0]),
        "f1_neu": float(f1_per_class[1]),
        "f1_pos": float(f1_per_class[2]),
        "recall_neg": float(recall_score(labels, preds, average=None)[0]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="rubert_base_lora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--resume-adapter", action="store_true", help="Продолжить обучение уже сохранённого адаптера")
    args = parser.parse_args()

    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")

    out_dir = MODELS_DIR / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DistillationDataCollator(tokenizer=tokenizer)

    train_ds = DistillationSentimentDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, args.max_len)
    val_ds = DistillationSentimentDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, args.max_len)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )

    if args.resume_adapter and (out_dir / "adapter_config.json").exists():
        print(f"Подгружаем сохранённый LoRA-адаптер из {out_dir} для дообучения...")
        model = PeftModel.from_pretrained(base_model, str(out_dir), is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier", "pooler"],
        )
        model = get_peft_model(base_model, lora_config)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Запуск {args.mode}: обучаемых параметров {train_p:,} / {total_p:,} ({100 * train_p / total_p:.2f}%)")

    raw_weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=train_df["label"].to_numpy())
    class_weights = torch.tensor(np.sqrt(raw_weights), dtype=torch.float32)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=RANDOM_SEED,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = FocalDistillationTrainer(
        class_weights=class_weights,
        gamma=2.0,
        kd_alpha=0.0,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "train_seconds": round(elapsed, 2), "log_history": trainer.state.log_history}, f, indent=2)
    print(f"Готово за {elapsed:.1f} сек! Модель сохранена в {out_dir}")


if __name__ == "__main__":
    main()