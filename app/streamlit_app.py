import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import SentimentPredictor
from src.config import FIGURES_DIR

st.set_page_config(
    page_title="Анализ тональности отзывов (rubert-tiny2 + LoRA)",
    page_icon="💬",
    layout="wide",
)


@st.cache_resource
def get_predictor():
    return SentimentPredictor()


predictor = get_predictor()

st.title("💬 Классификация тональности русскоязычных отзывов")
st.caption("Модель: `cointegrated/rubert-tiny2` + PEFT LoRA (r=8) | Нормализация эмодзи и сленга")

tab1, tab2, tab3 = st.tabs(["🔍 Анализ отзыва и токенизация", "📋 Пакетная проверка", "📊 Метрики и графики"])

with tab1:
    presets = {
        "Свой текст": "",
        "Негатив + эмодзи": "Товар полный отстой 🤬💩 деньги на ветер!! Не берите этот шлак 😭",
        "Позитив + сленг и эмодзи": "Кайф, доставка пушка 🔥❤️ лютый топчик, рекомендую бро 👍",
        "Нейтральный отзыв": "Ну такое, норм за свои бабки 🤷‍♂️ упаковано обычно, посмотрим как в работе",
        "Сарказм (сложный кейс)": "Молодцы, доставили всего за две недели вместо двух дней, браво 👏",
    }

    selected_preset = st.selectbox("Выберите тестовый пример или введите свой:", list(presets.keys()))
    default_text = presets[selected_preset] if selected_preset != "Свой текст" else "Отличный сервис, всё пришло быстро 🔥"

    user_text = st.text_area("Текст отзыва:", value=default_text, height=110)

    if st.button("Определить тональность", type="primary"):
        if not user_text.strip():
            st.warning("Введите текст отзыва.")
        else:
            res = predictor.predict(user_text)
            tok_info = predictor.inspect_tokens(user_text)

            col1, col2, col3 = st.columns(3)
            badge = {"Негативный": "🔴", "Нейтральный": "🟡", "Позитивный": "🟢"}[res["label"]]
            col1.metric("Тональность", f"{badge} {res['label']}")
            col2.metric("Уверенность модели", f"{res['confidence'] * 100:.1f}%")
            col3.metric("Время отклика (CPU)", f"{res['latency_ms']} мс")

            st.subheader("Распределение вероятностей по классам")
            prob_df = pd.DataFrame(
                {"Класс": list(res["probabilities"].keys()), "Вероятность": list(res["probabilities"].values())}
            ).set_index("Класс")
            st.bar_chart(prob_df)

            st.divider()
            st.subheader("🔬 Влияние предобработки на токенизацию (`rubert-tiny2`)")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(f"**Без демоджизации** (`[UNK]` токенов: `{tok_info['raw_unk_count']}`)")
                st.code(" | ".join(tok_info["raw_tokens"]), language="text")
            with c_right:
                st.markdown(f"**После `demojize`** (`[UNK]` токенов: `{tok_info['clean_unk_count']}`)")
                st.code(" | ".join(tok_info["clean_tokens"]), language="text")

with tab2:
    st.markdown("Введите несколько отзывов (по одному на строку) для пакетной маршрутизации:")
    batch_input = st.text_area(
        "Список отзывов:",
        value="Ужасное качество, сломалось на второй день 😡\nОбычный товар, соответствует описанию\nСупер, жена в восторге ❤️🔥",
        height=150,
    )
    if st.button("Запустить пакетный анализ"):
        lines = [line.strip() for line in batch_input.splitlines() if line.strip()]
        if lines:
            rows = []
            for line in lines:
                r = predictor.predict(line)
                rows.append({
                    "Отзыв": r["text"],
                    "Класс": r["label"],
                    "Уверенность": r["confidence"],
                    "Приоритет": "🚨 Срочно в поддержку" if r["label"] == "Негативный" else "Авто-обработка",
                    "Время (мс)": r["latency_ms"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab3:
    st.subheader("Сравнение моделей на отложенной тестовой выборке (4 000 отзывов)")
    metrics_csv = FIGURES_DIR / "metrics_summary.csv"
    if metrics_csv.exists():
        st.dataframe(pd.read_csv(metrics_csv), use_container_width=True)

    c1, c2 = st.columns(2)
    if (FIGURES_DIR / "confusion_matrix_lora.png").exists():
        c1.image(str(FIGURES_DIR / "confusion_matrix_lora.png"), caption="Матрица ошибок LoRA")
    if (FIGURES_DIR / "speed_quality_tradeoff.png").exists():
        c2.image(str(FIGURES_DIR / "speed_quality_tradeoff.png"), caption="Компромисс качество / скорость")
    if (FIGURES_DIR / "learning_curves.png").exists():
        st.image(str(FIGURES_DIR / "learning_curves.png"), caption="Кривые обучения")
