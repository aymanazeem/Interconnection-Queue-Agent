import pytest
import tiktoken

from src.config import Settings, settings


class StandInEncoding:
    """Counts one token per four characters, enough for tests that only need a token count."""

    def encode(self, text: str) -> list[int]:
        return [0] * -(-len(text) // 4)


@pytest.fixture(autouse=True)
def offline_and_unpaid(monkeypatch):
    # every test starts as a dry run with no key, whatever the developer's .env holds, so a test
    # that forgets to mock the model cannot spend money. tests that need a paid path set both.
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(settings, "openai_api_key", "")
    # the developer's .env may name other models, so tests request and price the defaults.
    for field in ("chat_model", "extract_model", "embed_model"):
        monkeypatch.setattr(settings, field, Settings.model_fields[field].default)
    # ChatOpenAI refuses a proxy set in the shell alongside the stub client some tests pass it.
    monkeypatch.delenv("OPENAI_PROXY", raising=False)
    # tiktoken downloads its encodings on first use, so token counts use a local stand-in.
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda model: StandInEncoding())
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: StandInEncoding())
