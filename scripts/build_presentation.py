from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt

OUT_PPTX = Path("reports/Презентация_защиты.pptx")


def build_pptx():
    prs = Presentation()
    slides_content = [
        ("Сервис анализа тональности русскоязычных отзывов на базе RuBERT + LoRA с детектором сарказма",
         "Курсовая работа по дисциплине «Прикладные задачи искусственного интеллекта» (Вариант 1)\nВыполнил: Чубаров А. Р."),
        ("1. Актуальность и постановка задачи",
         "• Автоматическая маршрутизация отзывов в e-commerce и техподдержке\n• Проблемы: сленг, эмодзи, конструктивные отрицания (литоты) и скрытый сарказм\n• Цели: Test Macro F1 >= 0.78, распознавание сарказма и отклик сервиса < 100 мс"),
        ("2. Выбор базовой модели и метод LoRA",
         "• Базовый энкодер: DeepPavlov/rubert-base-cased (12 слоёв, 768 dim, 177.9M параметров)\n• PEFT LoRA (r=64, alpha=128): обучается 11.21M параметров (5.93%) в 6 ГБ VRAM\n• merge_and_unload(): слияние весов без накладных расходов на задержку инференса"),
        ("3. Гибридный нейро-символический детектор сарказма",
         "• Препроцессинг: разметка ироничных кавычек [ирония] и русская демоджизация\n• Проверка несоответствия характеристикам карточки товара (product_context)\n• Анализ конфликта клауз (похвала + факт дефекта) и учёт конструктивных литот"),
        ("4. Результаты экспериментов (test.parquet, N = 4000)",
         "• rubert-tiny2 (r=32): Accuracy 78.80%, Macro F1 = 0.7801\n• rubert-base (r=16, 2 эпохи): Accuracy 79.67%, Macro F1 = 0.7848, F1 Neutral = 0.6812\n• rubert-base (r=64, 2 эпохи): Accuracy 79.45%, Macro F1 = 0.7887, F1 Neutral = 0.7043\n• GPU latency: 6.95 мс/текст"),
        ("5. Интеграционный стресс-тест и продакшн-контур",
         "• Стресс-тест (24 сложных кейса): 21 / 24 (87.5%), детекция сарказма — 8 / 8 (100%)\n• Стек развёртывания: FastAPI REST API (/predict, /docs) + SPA Web UI (96 пресетов) + Docker\n• Все целевые бизнес-, ML- и системные критерии успешно выполнены"),
    ]

    for idx, (title, body) in enumerate(slides_content):
        layout = prs.slide_layouts[0] if idx == 0 else prs.slide_layouts[1]
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = title
        slide.placeholders[1].text = body

    prs.save(str(OUT_PPTX))
    print("Презентация сохранена в:", OUT_PPTX)


if __name__ == "__main__":
    build_pptx()