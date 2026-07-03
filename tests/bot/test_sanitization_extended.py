from bot.sanitization import redact_text, REDACTION


def test_redacts_discord_webhook_url(monkeypatch):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/webhook/abcdef123456")
    text = "trace contains https://example.invalid/webhook/abcdef123456 here"
    out = redact_text(text)
    assert "abcdef123456" not in out
    assert REDACTION in out


def test_redacts_generic_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "sk-test-1234567890")
    out = redact_text("key=sk-test-1234567890 end")
    assert "sk-test-1234567890" not in out
    assert REDACTION in out


def test_does_not_redact_short_values(monkeypatch):
    monkeypatch.setenv("API_KEY", "short")
    out = redact_text("value short remains")
    assert "short" in out
    assert REDACTION not in out


def test_unset_secret_is_noop(monkeypatch):
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    out = redact_text("hello world")
    assert out == "hello world"
