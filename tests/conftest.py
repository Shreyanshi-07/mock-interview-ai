"""Pytest configuration ensuring offline-by-default isolation from live Gemini credentials."""

import os
import sys

import pytest

# Force offline mode BEFORE any test module imports app.services.llm_service,
# since llm_service calls load_dotenv() (override=False) and constructs genai.Client at import time.
os.environ["USE_MOCK_DATA"] = "true"
os.environ["GEMINI_API_KEY"] = ""


@pytest.fixture(autouse=True)
def isolate_gemini_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test offline by default unless the test explicitly patches live-client hooks.

    Tests that intentionally exercise live Gemini behavior using ``@patch`` on
    ``is_live_client_ready`` and ``client`` still work because unittest.mock
    patches apply inside the test call after fixture setup and unwind before
    fixture teardown.
    """
    monkeypatch.setenv("USE_MOCK_DATA", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    llm_mod = sys.modules.get("app.services.llm_service")
    if llm_mod is not None:
        monkeypatch.setattr(llm_mod, "USE_MOCK_DATA", True)
        monkeypatch.setattr(llm_mod, "client", None)

    fb_mod = sys.modules.get("app.services.feedback_service")
    if fb_mod is not None:
        monkeypatch.setattr(fb_mod, "client", None)
