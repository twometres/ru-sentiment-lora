from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LENGTH = 128
RANDOM_SEED = 42

# Единая схема меток для всего пайплайна
LABEL2ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES_RU = {
    0: "Негативный",
    1: "Нейтральный",
    2: "Позитивный",
}

# Базовые гиперпараметры обучения
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE_FULL = 3e-5
LEARNING_RATE_LORA = 3e-4
