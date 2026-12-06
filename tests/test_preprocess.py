from src.preprocess import clean_text

def test_removes_urls_and_emails():
    text = "Contact me at john@gmail.com or visit https://github.com/john"
    result = clean_text(text)
    assert "gmail" not in result
    assert "github" not in result

def test_lowercases_and_strips_symbols():
    assert clean_text("Python, SQL!!") == "python sql"