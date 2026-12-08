import pandas as pd
from src.config import PROCESSED_DATA_DIR, ROOT_DIR, LABEL_NAMES_RU


def run_error_analysis():
    df = pd.read_parquet(PROCESSED_DATA_DIR / "test_predictions.parquet")
    errors = df[df["label"] != df["pred"]].copy()

    errors["true_name"] = errors["label"].map(LABEL_NAMES_RU)
    errors["pred_name"] = errors["pred"].map(LABEL_NAMES_RU)

    print(f"Всего примеров в тесте: {len(df)}")
    print(f"Ошибок модели LoRA: {len(errors)} ({100 * len(errors) / len(df):.2f}%)\n")

    print("=== РАСПРЕДЕЛЕНИЕ ПАР ОШИБОК (Истинный -> Предсказанный) ===")
    pair_counts = errors.groupby(["true_name", "pred_name"]).size().sort_values(ascending=False)
    print(pair_counts.to_string())

    # 1. Топ-10 высокоуверенных ошибок (High-confidence errors)
    high_conf = errors.sort_values(by="conf", ascending=False).head(10)
    print("\n=== ТОП-10 ВЫСОКОУВЕРЕННЫХ ОШИБОК ===")
    for idx, row in high_conf.iterrows():
        print(f"[Conf: {row['conf']:.3f}] True: {row['true_name']} | Pred: {row['pred_name']} | Source: {row['source']}")
        print(f"  Raw : {row['raw_text'][:180]}")
        print(f"  Clean: {row['text'][:180]}")
        print("-" * 80)

    # 2. Ошибки на текстах с эмодзи (где сработал [EMOJI])
    emoji_errors = errors[errors["text"].str.contains(r"\[[a-z_]+\]", regex=True)].sort_values(by="conf", ascending=False).head(8)
    print("\n=== ТОП ОШИБОК НА ТЕКСТАХ С ЭМОДЗИ ===")
    for idx, row in emoji_errors.iterrows():
        print(f"[Conf: {row['conf']:.3f}] True: {row['true_name']} | Pred: {row['pred_name']}")
        print(f"  Raw : {row['raw_text'][:180]}")
        print("-" * 80)

    out_path = ROOT_DIR / "reports" / "error_examples.csv"
    combined = pd.concat([high_conf, emoji_errors]).drop_duplicates(subset=["raw_text"])
    combined[["raw_text", "text", "source", "true_name", "pred_name", "conf", "prob_neg", "prob_neu", "prob_pos"]].to_csv(
        out_path, index=False, encoding="utf-8-sig"
    )
    print(f"\nПодборка ошибок сохранена в {out_path}")


if __name__ == "__main__":
    run_error_analysis()
