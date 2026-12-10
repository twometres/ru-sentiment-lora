from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_all_figures():
    models = [
        "rubert-tiny2\n(r=32, 4 ep)",
        "rubert-base\n(r=16, 1 ep)",
        "rubert-base\n(r=16, 2 ep)",
        "rubert-base\n(r=64, 1 ep)",
        "rubert-base\n(r=64, 2 ep)",
    ]
    acc = [0.7880, 0.7917, 0.7967, 0.7940, 0.7945]
    macro_f1 = [0.7801, 0.7839, 0.7848, 0.7849, 0.7887]

    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - width / 2, acc, width, label="Test Accuracy", color="#3b82f6")
    b2 = ax.bar(x + width / 2, macro_f1, width, label="Test Macro F1", color="#10b981")
    ax.set_ylim(0.76, 0.81)
    ax.set_ylabel("Score")
    ax.set_title("Сравнение конфигураций RuBERT + LoRA на test.parquet (N = 4000)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "experiments_comparison.png", dpi=180)
    plt.close()

    # График F1 по классам (r=16 vs r=64, 2 эпохи)
    classes = ["Негативный", "Нейтральный", "Позитивный", "Macro F1"]
    f1_r16 = [0.8237, 0.6812, 0.8494, 0.7848]
    f1_r64 = [0.8181, 0.7043, 0.8438, 0.7887]
    xc = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(xc - width / 2, f1_r16, width, label="LoRA r=16 (1.79% пар.)", color="#6366f1")
    ax.bar(xc + width / 2, f1_r64, width, label="LoRA r=64 (5.93% пар.)", color="#f59e0b")
    ax.set_ylim(0.62, 0.90)
    ax.set_ylabel("F1-score")
    ax.set_title("Баланс F1-меры по классам: LoRA r=16 vs r=64 (2 эпохи)")
    ax.set_xticks(xc)
    ax.set_xticklabels(classes)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_f1_breakdown.png", dpi=180)
    plt.close()
    print("Графики сохранены в", FIG_DIR)


if __name__ == "__main__":
    build_all_figures()