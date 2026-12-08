import emoji
from transformers import AutoTokenizer
from src.config import MODEL_NAME


TEST_SAMPLES = [
    "Товар полный отстой 🤬💩 деньги на ветер!!",
    "Кайф, доставка пушка 🔥❤️ рекомендую бро",
    "Ну такое, норм за свои бабки 🤷‍♂️",
    "УЖАС!!! Не берите этот шлак 😭😭😭",
    "Имба, лютый топчик 👍🔥",
]


def analyze_tokenization():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    unk_id = tokenizer.unk_token_id

    print(f"Модель: {MODEL_NAME}")
    print(f"Размер словаря: {tokenizer.vocab_size}, UNK token: '{tokenizer.unk_token}' (id={unk_id})\n")
    print("=" * 80)

    raw_unk_total = 0
    demojized_unk_total = 0

    for text in TEST_SAMPLES:
        # 1. Без обработки
        enc_raw = tokenizer(text, add_special_tokens=False)
        tokens_raw = tokenizer.convert_ids_to_tokens(enc_raw["input_ids"])
        unk_raw = enc_raw["input_ids"].count(unk_id)
        raw_unk_total += unk_raw

        # 2. С демоджизацией (переводим эмодзи в текстовые теги без двоеточий)
        text_demoj = emoji.demojize(text, delimiters=(" [EMOJI: ", "] "))
        enc_demoj = tokenizer(text_demoj, add_special_tokens=False)
        tokens_demoj = tokenizer.convert_ids_to_tokens(enc_demoj["input_ids"])
        unk_demoj = enc_demoj["input_ids"].count(unk_id)
        demojized_unk_total += unk_demoj

        print(f"Исходный текст : {text}")
        print(f"Токены (raw)   : {tokens_raw} | [UNK]: {unk_raw}")
        print(f"После demojize : {text_demoj}")
        print(f"Токены (clean) : {tokens_demoj} | [UNK]: {unk_demoj}")
        print("-" * 80)

    print(f"\nИТОГО [UNK] на тестовых примерах: ДО = {raw_unk_total}, ПОСЛЕ demojize = {demojized_unk_total}")


if __name__ == "__main__":
    analyze_tokenization()
