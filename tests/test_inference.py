from src.inference import SentimentPredictor


def test_preprocess_quotes_and_emoji():
    raw = '«Премиальный» звук 🙃'
    clean = SentimentPredictor.preprocess(raw)
    assert "[ирония]" in clean
    assert "Премиальный" in clean


def test_context_mismatch_detection():
    pred = SentimentPredictor.__new__(SentimentPredictor)
    reason = pred._check_context_mismatch(
        "Залил кипяток в 8 утра, в 9 уже пью холодный чай",
        "Термос металлический 1 л, удержание тепла до 24 часов",
    )
    assert reason is not None
    assert "удержания тепла" in reason