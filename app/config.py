"""Application configuration loaded from environment / .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings with sensible defaults.

    Every value can be overridden via environment variable. Defaults are
    chosen so the service runs without any external accounts (LLM falls
    back to a deterministic mock when no API key is configured).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(
        default="claude-haiku-4-5-20251001", alias="ANTHROPIC_MODEL"
    )

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )

    # Chunking
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE", ge=100)
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP", ge=0)

    # Retrieval
    top_k: int = Field(default=5, alias="TOP_K", ge=1, le=50)

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def use_real_llm(self) -> bool:
        return bool(self.anthropic_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor — safe to call from anywhere."""
    return Settings()
