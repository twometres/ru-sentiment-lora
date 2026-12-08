import json
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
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
    if mode in {"baseline", "full_ft"}:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    elif mode in {"lora", "lora_large", "lora_v2"}:
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
        model = PeftModel.from_pretrained(base_model, str(model_dir))
        model = model.merge_and_unload()
    else:
        raise ValueError(mode)
    model.to(device)
    model.eval()
    return model, tokenizer


def get_probs(model, tokenizer, texts: list[str], device: torch.device, batch_size: int = 128) -> np.ndarray:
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
            all_probs.extend(probs)
    return np.array(all_probs)


def tune_class_multipliers(val_probs: np.ndarray, val_labels: np.ndarray) -> np.ndarray:
    def loss_func(weights):
        scaled = val_probs * weights
        preds = np.argmax(scaled, axis=-1)
        return -f1_score(val_labels, preds, average="macro")

    res = minimize(
        loss_func,
        x0=np.array([1.0, 1.0, 1.0]),
        method="Nelder-Mead",
        options={"maxiter": 500},
    )
    best_w = res.x / res.x[0]
    return best_w


def evaluate_on_test(model, tokenizer, texts: list[str], labels: np.ndarray, device: torch.device, multipliers=None):
    all_probs = get_probs(model, tokenizer, texts, device)
    if multipliers is not None:
        scaled_probs = all_probs * multipliers
        all_preds = np.argmax(scaled_probs, axis=-1)
    else:
        all_preds = np.argmax(all_probs, axis=-1)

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
    configs = [
        ("baseline", "Baseline (Frozen)"),
        ("lora", "LoRA Base (r=8, 10k)"),
        ("lora_large", "LoRA Large (r=16, 60k)"),
        ("full_ft", "Full Fine-Tuning (100%)"),
        ("lora_v2", "LoRA Max (r=32, 266k, RU-emoji)"),
    ]
    for mode, label_name in configs:
        meta_path = MODELS_DIR / mode / "train_meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        eval_epochs, eval_loss, eval_f1 = [], [], []
        for entry in meta["log_history"]:
            if "eval_loss" in entry:
                eval_epochs.append(entry["epoch"])
                eval_loss.append(entry["eval_loss"])
                eval_f1.append(entry["eval_f1_macro"])

        axes[0].plot(eval_epochs, eval_loss, marker="o", label=label_name)
        axes[1].plot(eval_epochs, eval_f1, marker="o", label=label_name)

    axes[0].set_title("Validation Loss по эпохам")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Macro F1 по эпохам")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "learning_curves.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    labels = [LABEL_NAMES_RU[i] for i in range(3)]
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Матрица ошибок (LoRA Max r=32 + Tuned, Test)")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_lora.png", dpi=150)
    plt.close()


def plot_tradeoff(results_df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(results_df))
    width = 0.35

    ax1.bar(x - width / 2, results_df["f1_macro"], width, label="Macro F1 (выше = лучше)", color="#2b5c8f")
    ax1.set_ylabel("Macro F1", color="#2b5c8f")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df["model"], rotation=15, ha="right")

    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, results_df["latency_p50_ms"], width, label="Latency p50, мс (ниже = лучше)", color="#e07a5f")
    ax2.set_ylabel("Задержка CPU p50 (мс)", color="#e07a5f")

    plt.title("Компромисс качество / скорость инференса на CPU")
    fig.tight_layout()
    plt.savefig(FIGURES_DIR / "speed_quality_tradeoff.png", dpi=150)
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для оценки: {device}")

    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    y_val = val_df["label"].to_numpy()
    y_true = test_df["label"].to_numpy()

    summary_rows = []

    if (MODELS_DIR / "baseline").exists():
        m, t = load_model("baseline", device)
        met, _, _ = evaluate_on_test(m, t, test_df["text_raw_clean"].tolist(), y_true, device)
        summary_rows.append({"model": "Baseline (Frozen)", **met})

    if (MODELS_DIR / "lora").exists():
        m, t = load_model("lora", device)
        met, _, _ = evaluate_on_test(m, t, test_df["text"].tolist(), y_true, device)
        summary_rows.append({"model": "LoRA Base (r=8, 10k)", **met})

    if (MODELS_DIR / "lora_large").exists():
        m, t = load_model("lora_large", device)
        met, _, _ = evaluate_on_test(m, t, test_df["text"].tolist(), y_true, device)
        summary_rows.append({"model": "LoRA Large (r=16, 60k)", **met})

    if (MODELS_DIR / "full_ft").exists():
        m, t = load_model("full_ft", device)
        met, _, _ = evaluate_on_test(m, t, test_df["text"].tolist(), y_true, device)
        summary_rows.append({"model": "Full Fine-Tuning (100%)", **met})

    # Максимальная модель lora_v2
    v2_model, v2_tok = load_model("lora_v2", device)
    v2_metrics_raw, _, _ = evaluate_on_test(v2_model, v2_tok, test_df["text"].tolist(), y_true, device)
    summary_rows.append({"model": "LoRA Max (r=32, 266k)", **v2_metrics_raw})

    # Подбираем оптимальные множители вероятностей на val.parquet
    v2_model.to(device)
    val_probs = get_probs(v2_model, v2_tok, val_df["text"].tolist(), device)
    best_mult = tune_class_multipliers(val_probs, y_val)
    print(f"Оптимальные множители классов (по val): {best_mult.round(4)}")
    with open(MODELS_DIR / "lora_v2" / "class_multipliers.json", "w", encoding="utf-8") as f:
        json.dump({"multipliers": best_mult.tolist()}, f, indent=2)

    v2_metrics_tuned, best_preds, best_probs = evaluate_on_test(
        v2_model, v2_tok, test_df["text"].tolist(), y_true, device, multipliers=best_mult
    )
    summary_rows.append({"model": "LoRA Max + Threshold Tuning", **v2_metrics_tuned})

    results_df = pd.DataFrame(summary_rows)
    print("\n=== ИТОГОВАЯ ТАБЛИЦА МЕТРИК (TEST) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(FIGURES_DIR / "metrics_summary.csv", index=False)

    print("\n=== ОТЧЁТ ПО КЛАССАМ (LoRA Max + Threshold Tuning) ===")
    print(classification_report(y_true, best_preds, target_names=[LABEL_NAMES_RU[i] for i in range(3)], digits=4))

    test_eval_df = test_df.copy()
    test_eval_df["pred"] = best_preds
    test_eval_df["conf"] = np.max(best_probs, axis=-1)
    test_eval_df["prob_neg"] = best_probs[:, 0]
    test_eval_df["prob_neu"] = best_probs[:, 1]
    test_eval_df["prob_pos"] = best_probs[:, 2]
    test_eval_df.to_parquet(PROCESSED_DATA_DIR / "test_predictions.parquet", index=False)

    plot_learning_curves()
    plot_confusion_matrix(y_true, best_preds)
    plot_tradeoff(results_df)
    print(f"\nГрафики и таблицы обновлены в {FIGURES_DIR}")


if __name__ == "__main__":
    main()
