"""Application configuration with safe, credential-free defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_prefix="MOSAIC_",
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    sec_user_agent: str = ""
    sec_requests_per_second: float = Field(default=8.0, gt=0, le=10)
    sec_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    llm_provider: Literal["deterministic", "openai"] = "deterministic"
    storage_backend: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql+psycopg://mosaic:mosaic@localhost:5432/mosaic"
    embedding_dimensions: int = Field(default=1024, ge=32, le=4096)
    retrieval_embedding_key: str = "mosaic-hashing-v1@d1024"
    embedding_device: str = "auto"
    hf_cache_path: Path = Path("artifacts/hf-cache")
    artifact_path: Path = Path("artifacts/raw")
    trace_path: Path = Path("traces/mosaic.jsonl")
    groundedness_threshold: float = Field(default=0.85, ge=0, le=1)
    max_revisions: int = Field(default=3, ge=0, le=10)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    max_retrieval_candidates: int = Field(default=40, ge=1, le=200)
    request_timeout_seconds: int = Field(default=180, ge=1, le=3600)
    allowed_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "https://mosaic-equity-research.mehulgarg596.chatgpt.site",
    )

    @field_validator("log_level")
    @classmethod
    def uppercase_log_level(cls, value: str) -> str:
        return value.upper()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
