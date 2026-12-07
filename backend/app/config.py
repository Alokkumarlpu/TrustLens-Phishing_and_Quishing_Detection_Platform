"""Settings from environment variables. No secrets have defaults here."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    # SQLite for local dev; docker-compose sets a PostgreSQL URL.
    database_url: str = "sqlite:///./trustlens_dev.db"
    redis_url: str = "redis://localhost:6379/0"
    # "rq" = enqueue to the background worker; "inline" = run in-process (tests/dev).
    task_mode: Literal["rq", "inline"] = "inline"
    rq_queue: str = "scans"
    job_timeout_s: int = 120

    max_upload_bytes: int = 10 * 1024 * 1024
    max_url_length: int = 2048

    verdict_safe_max: int = 29
    verdict_suspicious_max: int = 69


@lru_cache
def get_settings() -> Settings:
    return Settings()
