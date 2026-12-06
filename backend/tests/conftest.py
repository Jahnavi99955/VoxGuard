import pytest

from app.core.config import get_settings
from app.services.llm import reset_llm_runtime_state


@pytest.fixture(autouse=True)
def _isolate_llm_env_from_dotenv(monkeypatch: pytest.MonkeyPatch):
    """Keep unit tests deterministic and independent of any local backend/.env LLM settings."""
    reset_llm_runtime_state()
    monkeypatch.setenv("VOXGUARD_LLM_ENABLED", "false")
    monkeypatch.setenv("VOXGUARD_LLM_REQUIRED", "false")
    monkeypatch.setenv("VOXGUARD_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("VOXGUARD_LLM_API_URL", "")
    monkeypatch.setenv("VOXGUARD_LLM_API_KEY", "")
    monkeypatch.setenv("VOXGUARD_LLM_MODEL", "")
    get_settings.cache_clear()
    yield
    reset_llm_runtime_state()
    get_settings.cache_clear()
