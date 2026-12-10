import re
import random
import emoji
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, RANDOM_SEED, LABEL2ID

CUSTOM_EMOJI_MAP = {
    "💩": " [какащке] ",
}

SARCASM_TEMPLATES = [
    "Какой «прекрасный» товар: {neg_core}, прямо мечта 🤡",
    "«Гениальное» решение: {neg_core}, выше всяких похвал 🙃",
    "Шикарное «качество», {neg_core}, всем советую 🤡",
    "Ну просто «идеально», {neg_core}, давно такого не видел 🙃",
    "Какая «удачная» покупка: {neg_core}, сплошное удовольствие 🤡",
]

POS_SLANG_TEMPLATES = [
    "Восторг!! {pos_core}, качество топ 😍👏 Спасибо продавцу!",
    "Просто пушка 🔥❤️ {pos_core}, лютый топчик, всем рекомендую 👍",
    "Кайф! {pos_core} 🚀🔥 За эту цену конкурентов вообще нет!",
    "Супер, {pos_core} ✨😍 Берите не думая, 10 из 10 👍",
    "Огонь, {pos_core} 🚀👏 Пользуюсь с удовольствием, спасибо магазину ❤️",
]


def normalize_text(text: str, use_demojize: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text.strip())
    if use_demojize:
        text = re.sub(r"[«\"]([а-яА-ЯёЁa-zA-Z0-9\s\-]{3,35})[»\"]", r" [ирония] \1 [/ирония] ", text)
        for em, alias in CUSTOM_EMOJI_MAP.items():
            text = text.replace(em, alias)
        text = emoji.demojize(text, delimiters=(" [", "] "), language="ru")
        text = text.replace("_", " ")
        text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_augmented_samples(
    train_df: pd.DataFrame,
    n_sarcasm: int = 1500,
    n_pos_slang: int = 6000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = random.Random(seed)
    aug_rows = []

    neg_pool = train_df[
        (train_df["label"] == LABEL2ID["negative"])
        & (train_df["text_raw_clean"].str.len().between(25, 110))
    ]["text_raw_clean"].tolist()

    for core in rng.sample(neg_pool, min(n_sarcasm, len(neg_pool))):
        core_clean = core.rstrip(".!?").strip()
        if len(core_clean) > 1:
            core_clean = core_clean[0].lower() + core_clean[1:]
        raw_sarc = rng.choice(SARCASM_TEMPLATES).format(neg_core=core_clean)
        aug_rows.append({
            "raw_text": raw_sarc,
            "label": LABEL2ID["negative"],
            "source": "aug_sarcasm",
            "text": normalize_text(raw_sarc, use_demojize=True),
            "text_raw_clean": normalize_text(raw_sarc, use_demojize=False),
        })

    pos_pool = train_df[
        (train_df["label"] == LABEL2ID["positive"])
        & (train_df["text_raw_clean"].str.len().between(20, 100))
    ]["text_raw_clean"].tolist()

    for core in rng.sample(pos_pool, min(n_pos_slang, len(pos_pool))):
        core_clean = core.rstrip(".!?").strip()
        if len(core_clean) > 1:
            core_clean = core_clean[0].lower() + core_clean[1:]
        raw_pos = rng.choice(POS_SLANG_TEMPLATES).format(pos_core=core_clean)
        aug_rows.append({
            "raw_text": raw_pos,
            "label": LABEL2ID["positive"],
            "source": "aug_pos_slang",
            "text": normalize_text(raw_pos, use_demojize=True),
            "text_raw_clean": normalize_text(raw_pos, use_demojize=False),
        })

    return pd.DataFrame(aug_rows)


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
    ds1 = load_dataset("ai-forever/ru-reviews-classification")
    for split_name in ds1.keys():
        df1 = ds1[split_name].to_pandas()
        text_col = "text" if "text" in df1.columns else df1.columns[0]
        label_col = "label" if "label" in df1.columns else df1.columns[-1]
        feat = ds1[split_name].features.get(label_col)
        df1["mapped_label"] = df1[label_col].apply(
            lambda x: map_ru_reviews_label(feat.int2str(int(x))) if hasattr(feat, "int2str") else map_ru_reviews_label(x)
        )
        frames.append(pd.DataFrame({"raw_text": df1[text_col].astype(str), "label": df1["mapped_label"], "source": "ru-reviews"}))

    ds2 = load_dataset("MonoHime/ru_sentiment_dataset")
    for split_name in ds2.keys():
        df2 = ds2[split_name].to_pandas()
        text_col = "text" if "text" in df2.columns else df2.columns[0]
        label_col = "sentiment" if "sentiment" in df2.columns else ("label" if "label" in df2.columns else df2.columns[-1])
        df2["mapped_label"] = df2[label_col].apply(map_monohime_label)
        frames.append(pd.DataFrame({"raw_text": df2[text_col].astype(str), "label": df2["mapped_label"], "source": "monohime"}))

    full_df = pd.concat(frames, ignore_index=True).dropna(subset=["raw_text", "label"]).copy()
    full_df["label"] = full_df["label"].astype(int)
    full_df["text"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=True))
    full_df["text_raw_clean"] = full_df["raw_text"].apply(lambda x: normalize_text(x, use_demojize=False))

    full_df = full_df[full_df["text_raw_clean"].str.len() >= 3]
    full_df = full_df.drop_duplicates(subset=["text_raw_clean"]).reset_index(drop=True)
    return full_df


def prepare_splits(max_val: int = 4000, max_test: int = 4000, n_sarcasm: int = 1500, n_pos_slang: int = 6000):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_unify()

    train_df, temp_df = train_test_split(df, test_size=(max_val + max_test), random_state=RANDOM_SEED, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=max_test, random_state=RANDOM_SEED, stratify=temp_df["label"])

    aug_df = generate_augmented_samples(train_df, n_sarcasm=n_sarcasm, n_pos_slang=n_pos_slang)
    train_df = pd.concat([train_df, aug_df], ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Добавлено {len(aug_df)} сбалансированных примеров (1500 сарказм + 6000 позитивный сленг) в train.")

    assert len(set(train_df["text_raw_clean"]) & set(val_df["text_raw_clean"])) == 0
    assert len(set(train_df["text_raw_clean"]) & set(test_df["text_raw_clean"])) == 0

    train_df.to_parquet(PROCESSED_DATA_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DATA_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DATA_DIR / "test.parquet", index=False)
    print(f"Сохранено: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


if __name__ == "__main__":
    prepare_splits()