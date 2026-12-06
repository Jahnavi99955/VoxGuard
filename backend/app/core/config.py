from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VOXGUARD_",
        extra="ignore"
    )

    app_name: str = "VOXGUARD"
    environment: str = "development"
    api_prefix: str = "/api/v1"

    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'voxguard.db').as_posix()}"
    db_echo: bool = False

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    storage_dir: Path = BACKEND_DIR / "data" / "audio"
    log_dir: Path = BACKEND_DIR / "logs"
    log_level: str = "INFO"

    ml_model_path: Path = REPO_ROOT / "ml" / "models" / "classifier.joblib"
    ml_metrics_path: Path = REPO_ROOT / "ml" / "models" / "metrics.json"
    ml_violation_threshold: float = 0.80
    ml_ambiguity_threshold: float = 0.50

    whisper_model: str = "tiny"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    model_cache_dir: Path = BACKEND_DIR / "data" / "models"
    diarization_enabled: bool = True
    diarization_backend: str = "sherpa-onnx"
    diarization_dir: Path = BACKEND_DIR / "data" / "models" / "diarization"
    diarization_min_confidence: float = 0.50
    diarization_cluster_threshold: float = 0.50
    hf_token: str = ""
    transcription_max_attempts: int = 3
    max_upload_mb: int = 50

    llm_enabled: bool = False
    llm_required: bool = False
    llm_provider: str = "openai-compatible"
    llm_api_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_s: float = 15.0
    llm_max_retries: int = 1
    llm_max_messages: int = 40
    llm_max_chars: int = 8000
    llm_ambiguity_threshold: float = 0.50
    llm_violation_threshold: float = 0.80

    rate_limit_per_minute: int = 600

    test_report_path: Path = BACKEND_DIR / "tests" / "reports" / "pytest-junit.xml"
    benchmark_results_dir: Path = REPO_ROOT / "benchmarks" / "results"
    datasets_dir: Path = REPO_ROOT / "datasets"

    seed_demo_data: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()