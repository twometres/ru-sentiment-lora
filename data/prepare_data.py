import re
import emoji
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, RANDOM_SEED, LABEL2ID


def normalize_text(text: str, use_demojize: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    # Схлопываем множественные пробелы и переносы строк
    text = re.sub(r"\s+", " ", text)
    if use_demojize:
        text = emoji.demojize(text, delimiters=(" [", "] "))
        text = re.sub(r"\s+", " ", text).strip()
    return text


def map_ru_reviews_label(label) -> int | None:
    # В ai-forever/ru-reviews-classification метки обычно строковые или ClassLabel
    val = str(label).lower().strip()
    if val in {"0", "negative", "neg"}:
        return LABEL2ID["negative"]
    if val in {"1", "neutral", "neautral", "neu"}:
        return LABEL2ID["neutral"]
    if val in {"2", "positive", "pos"}:
        return LABEL2ID["positive"]
    return None


def map_monohime_label(label) -> int | None:
    # В MonoHime/ru_sentiment_dataset: 0 - neutral, 1 - positive, 2 - negative
    val = str(label).lower().strip()
    if val in {"2", "negative", "neg"}:
        return LABEL2ID["negative"]
    if val in {"0", "neutral", "neu"}:
        return LABEL2ID["neutral"]
    if val in {"1", "positive", "pos"}:
        return LABEL2ID["positive"]
    return None


def load_and_unify() -> pd.DataFrame:
    frames = []

    print("1. Загрузка ai-forever/ru-reviews-classification...")
    ds1 = load_dataset("ai-forever/ru-reviews-classification")
    for split_name in ds1.keys():
        df1 = ds1[split_name].to_pandas()
        text_col = "text" if "text" in df1.columns else df1.columns[0]
        label_col = "label" if "label" in df1.columns else df1.columns[-1]

        # Если label — индекс ClassLabel, переводим в имя класса при наличии features
        feat = ds1[split_name].features.get(label_col)
        if hasattr(feat, "int2str"):
            df1["mapped_label"] = df1[label_col].apply(lambda x: map_ru_reviews_label(feat.int2str(int(x))))
        else:
            df1["mapped_label"] = df1[label_col].apply(map_ru_reviews_label)

        sub = pd.DataFrame({
            "raw_text": df1[text_col].astype(str),
            "label": df1["mapped_label"],
            "source": "ru-reviews"
        })
        frames.append(sub)

    print("2. Загрузка MonoHime/ru_sentiment_dataset...")
    ds2 = load_dataset("MonoHime/ru_sentiment_dataset")
    for split_name in ds2.keys():
        df2 = ds2[split_name].to_pandas()
        text_col = "text" if "text" in df2.columns else df2.columns[0]
        label_col = "sentiment" if "sentiment" in df2.columns else ("label" if "label" in df2.columns else df2.columns[-1])

        df2["mapped_label"] = df2[label_col].apply(map_monohime_label)
        sub = pd.DataFrame({
            "raw_text": df2[text_col].astype(str),
            "label": df2["mapped_label"],
            "source": "monohime"
        })
        frames.append(sub)

    full_df = pd.concat(frames, ignore_index=True)
    print(f"Всего загружено строк до очистки: {len(full_df)}")

    # Удаляем неизвестные метки и пустые тексты
    full_df = full_df.dropna(subset=["raw_text", "label"]).copy()
    full_df["label"] = full_df["label"].astype(int)
    full_df["text"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=True))
    full_df["text_raw_clean"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=False))

    # Фильтруем слишком короткие (< 3 символов) и удаляем точные дубликаты ДО split (защита от утечек)
    full_df = full_df[full_df["text_raw_clean"].str.len() >= 3]
    before_dedup = len(full_df)
    full_df = full_df.drop_duplicates(subset=["text_raw_clean"]).reset_index(drop=True)
    print(f"Удалено дубликатов: {before_dedup - len(full_df)}. Осталось уникальных: {len(full_df)}")

    return full_df


def prepare_splits(
    max_train: int = 30000,
    max_val: int = 4000,
    max_test: int = 4000,
):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_unify()

    print("\nРаспределение классов во всём очищенном датасете:")
    print(df["label"].value_counts().sort_index())

    # Стратифицированное разбиение 80 / 10 / 10
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=RANDOM_SEED, stratify=temp_df["label"]
    )

    # Ограничиваем размер выборок стратифицированно, чтобы обучение уверенно шло на ноутбуке / Colab T4
    if len(train_df) > max_train:
        train_df, _ = train_test_split(
            train_df, train_size=max_train, random_state=RANDOM_SEED, stratify=train_df["label"]
        )
    if len(val_df) > max_val:
        val_df, _ = train_test_split(
            val_df, train_size=max_val, random_state=RANDOM_SEED, stratify=val_df["label"]
        )
    if len(test_df) > max_test:
        test_df, _ = train_test_split(
            test_df, train_size=max_test, random_state=RANDOM_SEED, stratify=test_df["label"]
        )

    # Финальная проверка на отсутствие пересечений (data leakage check)
    train_texts = set(train_df["text_raw_clean"])
    val_texts = set(val_df["text_raw_clean"])
    test_texts = set(test_df["text_raw_clean"])
    assert len(train_texts & val_texts) == 0, "Утечка между train и val!"
    assert len(train_texts & test_texts) == 0, "Утечка между train и test!"
    assert len(val_texts & test_texts) == 0, "Утечка между val и test!"

    train_df.to_parquet(PROCESSED_DATA_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DATA_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DATA_DIR / "test.parquet", index=False)

    print(f"\nСохранено в {PROCESSED_DATA_DIR}:")
    print(f"  train: {len(train_df)} строк")
    print(f"  val  : {len(val_df)} строк")
    print(f"  test : {len(test_df)} строк")
    print("Проверка утечек (пересечение текстов): 0 (OK)")


if __name__ == "__main__":
    prepare_splits()
