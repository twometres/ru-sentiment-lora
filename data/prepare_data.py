import re
import emoji
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, RANDOM_SEED, LABEL2ID


def normalize_text(text: str, use_demojize: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text.strip())
    if use_demojize:
        text = emoji.demojize(text, delimiters=(" [", "] "), language="ru")
        text = text.replace("_", " ")
        text = re.sub(r"\s+", " ", text).strip()
    return text


def map_ru_reviews_label(label) -> int | None:
    val = str(label).lower().strip()
    if val in {"0", "negative", "neg"}:
        return LABEL2ID["negative"]
    if val in {"1", "neutral", "neautral", "neu"}:
        return LABEL2ID["neutral"]
    if val in {"2", "positive", "pos"}:
        return LABEL2ID["positive"]
    return None


def map_monohime_label(label) -> int | None:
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

        feat = ds1[split_name].features.get(label_col)
        if hasattr(feat, "int2str"):
            df1["mapped_label"] = df1[label_col].apply(lambda x: map_ru_reviews_label(feat.int2str(int(x))))
        else:
            df1["mapped_label"] = df1[label_col].apply(map_ru_reviews_label)

        frames.append(pd.DataFrame({
            "raw_text": df1[text_col].astype(str),
            "label": df1["mapped_label"],
            "source": "ru-reviews",
        }))

    print("2. Загрузка MonoHime/ru_sentiment_dataset...")
    ds2 = load_dataset("MonoHime/ru_sentiment_dataset")
    for split_name in ds2.keys():
        df2 = ds2[split_name].to_pandas()
        text_col = "text" if "text" in df2.columns else df2.columns[0]
        label_col = "sentiment" if "sentiment" in df2.columns else ("label" if "label" in df2.columns else df2.columns[-1])

        df2["mapped_label"] = df2[label_col].apply(map_monohime_label)
        frames.append(pd.DataFrame({
            "raw_text": df2[text_col].astype(str),
            "label": df2["mapped_label"],
            "source": "monohime",
        }))

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.dropna(subset=["raw_text", "label"]).copy()
    full_df["label"] = full_df["label"].astype(int)
    full_df["text"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=True))
    full_df["text_raw_clean"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=False))

    full_df = full_df[full_df["text_raw_clean"].str.len() >= 3]
    before_dedup = len(full_df)
    full_df = full_df.drop_duplicates(subset=["text_raw_clean"]).reset_index(drop=True)
    print(f"Удалено дубликатов: {before_dedup - len(full_df)}. Уникальных строк: {len(full_df)}")

    return full_df


def prepare_splits(
    max_train: int = 300000,
    max_val: int = 4000,
    max_test: int = 4000,
):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_unify()

    # Отделяем ровно 4000 val и 4000 test, всё остальное (~266 879 строк) идёт в train
    train_df, temp_df = train_test_split(
        df, test_size=(max_val + max_test), random_state=RANDOM_SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=max_test, random_state=RANDOM_SEED, stratify=temp_df["label"]
    )

    if len(train_df) > max_train:
        train_df, _ = train_test_split(
            train_df, train_size=max_train, random_state=RANDOM_SEED, stratify=train_df["label"]
        )

    assert len(set(train_df["text_raw_clean"]) & set(val_df["text_raw_clean"])) == 0
    assert len(set(train_df["text_raw_clean"]) & set(test_df["text_raw_clean"])) == 0
    assert len(set(val_df["text_raw_clean"]) & set(test_df["text_raw_clean"])) == 0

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
