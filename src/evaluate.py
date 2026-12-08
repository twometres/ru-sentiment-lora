import json
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    LABEL_NAMES_RU,
)


def load_model(mode: str, device: torch.device):
    model_dir = MODELS_DIR / mode
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if mode == "baseline":
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    elif mode == "lora":
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
        model = PeftModel.from_pretrained(base_model, str(model_dir))
        # Сливаем веса LoRA в базовую модель для максимальной скорости инференса!
        model = model.merge_and_unload()
    else:
        raise ValueError(mode)
    model.to(device)
    model.eval()
    return model, tokenizer


def evaluate_on_test(model, tokenizer, texts: list[str], labels: np.ndarray, device: torch.device, batch_size: int = 64):
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            all_preds.extend(preds)
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # Замер одиночного latency (имитация реального API-запроса на CPU)
    cpu_model = model.to("cpu")
    sample_texts = texts[:100]
    latencies_ms = []
    with torch.no_grad():
        for t in sample_texts:
            t0 = time.perf_counter()
            enc = tokenizer(t, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            _ = cpu_model(**enc)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    metrics = {
        "accuracy": round(float(accuracy_score(labels, all_preds)), 4),
        "f1_macro": round(float(f1_score(labels, all_preds, average="macro")), 4),
        "f1_neg": round(float(f1_score(labels, all_preds, average=None)[0]), 4),
        "f1_neu": round(float(f1_score(labels, all_preds, average=None)[1]), 4),
        "f1_pos": round(float(f1_score(labels, all_preds, average=None)[2]), 4),
        "recall_neg": round(float(recall_score(labels, all_preds, average=None)[0]), 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }
    return metrics, all_preds, all_probs


def plot_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode, label_name in [("baseline", "Baseline (Frozen + Raw)"), ("lora", "LoRA + Demojize")]:
        meta_path = MODELS_DIR / mode / "train_meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        train_steps, train_loss = [], []
        eval_epochs, eval_loss, eval_f1 = [], [], []
        for entry in meta["log_history"]:
            if "loss" in entry and "step" in entry:
                train_steps.append(entry["step"])
                train_loss.append(entry["loss"])
            if "eval_loss" in entry:
                eval_epochs.append(entry["epoch"])
                eval_loss.append(entry["eval_loss"])
                eval_f1.append(entry["eval_f1_macro"])

        axes[0].plot(train_steps, train_loss, label=f"{label_name} (train)", alpha=0.8)
        axes[1].plot(eval_epochs, eval_f1, marker="o", label=label_name)

    axes[0].set_title("Динамика Train Loss")
    axes[0].set_xlabel("Шаг обучения")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Качество на валидации (Macro F1)")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "learning_curves.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    labels = [LABEL_NAMES_RU[i] for i in range(3)]
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Матрица ошибок (LoRA + Demojize, Test)")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_lora.png", dpi=150)
    plt.close()


def plot_tradeoff(results_df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(results_df))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, results_df["f1_macro"], width, label="Macro F1 (выше = лучше)", color="#2b5c8f")
    ax1.set_ylabel("Macro F1", color="#2b5c8f")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df["model"])

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, results_df["latency_p50_ms"], width, label="Latency p50, мс (ниже = лучше)", color="#e07a5f")
    ax2.set_ylabel("Задержка CPU p50 (мс)", color="#e07a5f")

    plt.title("Компромисс качество / скорость инференса на CPU")
    fig.tight_layout()
    plt.savefig(FIGURES_DIR / "speed_quality_tradeoff.png", dpi=150)
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для оценки: {device}")

    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    y_true = test_df["label"].to_numpy()

    summary_rows = []

    # 1. Baseline
    base_model, base_tok = load_model("baseline", device)
    base_metrics, _, _ = evaluate_on_test(base_model, base_tok, test_df["text_raw_clean"].tolist(), y_true, device)
    summary_rows.append({"model": "Baseline (Frozen)", **base_metrics})

    # 2. LoRA merged (FP32)
    lora_model, lora_tok = load_model("lora", device)
    lora_metrics, lora_preds, lora_probs = evaluate_on_test(lora_model, lora_tok, test_df["text"].tolist(), y_true, device)
    summary_rows.append({"model": "LoRA (Merged FP32)", **lora_metrics})

    # 3. LoRA + Dynamic INT8 Quantization (CPU)
    quant_model = torch.quantization.quantize_dynamic(
        lora_model.to("cpu"), {torch.nn.Linear}, dtype=torch.qint8
    )
    quant_metrics, _, _ = evaluate_on_test(quant_model, lora_tok, test_df["text"].tolist(), y_true, torch.device("cpu"))
    summary_rows.append({"model": "LoRA + INT8 (CPU)", **quant_metrics})

    results_df = pd.DataFrame(summary_rows)
    print("\n=== ИТОГОВАЯ ТАБЛИЦА МЕТРИК (TEST) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(FIGURES_DIR / "metrics_summary.csv", index=False)

    print("\n=== ОТЧЁТ ПО КЛАССАМ (LoRA) ===")
    print(classification_report(y_true, lora_preds, target_names=[LABEL_NAMES_RU[i] for i in range(3)], digits=4))

    # Сохраняем предсказания на тесте для Этапа 7 (Анализ ошибок)
    test_eval_df = test_df.copy()
    test_eval_df["pred"] = lora_preds
    test_eval_df["conf"] = np.max(lora_probs, axis=-1)
    test_eval_df["prob_neg"] = lora_probs[:, 0]
    test_eval_df["prob_neu"] = lora_probs[:, 1]
    test_eval_df["prob_pos"] = lora_probs[:, 2]
    test_eval_df.to_parquet(PROCESSED_DATA_DIR / "test_predictions.parquet", index=False)

    plot_learning_curves()
    plot_confusion_matrix(y_true, lora_preds)
    plot_tradeoff(results_df)
    print(f"\nГрафики сохранены в {FIGURES_DIR}")


if __name__ == "__main__":
    main()
