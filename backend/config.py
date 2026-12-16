"""Centralized configuration, model limits, pricing, and security constants."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ABSTENTION_MESSAGE = "Insufficient information in the provided documents."
PRICING_EFFECTIVE_DATE = "2026-12-15"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys (server-only)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # Models
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL"
    )
    deepeval_judge_model: str = Field(
        default="openai/gpt-oss-120b", alias="DEEPEVAL_JUDGE_MODEL"
    )

    # Retrieval & Guardrails
    confidence_threshold: float = Field(default=-2.0, alias="CONFIDENCE_THRESHOLD")
    semantic_similarity_threshold: float = Field(
        default=0.65, alias="SEMANTIC_SIMILARITY_THRESHOLD"
    )
    max_upload_mb: int = Field(default=20, alias="MAX_UPLOAD_MB")
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    top_k_dense: int = Field(default=20, alias="TOP_K_DENSE")
    top_k_sparse: int = Field(default=20, alias="TOP_K_SPARSE")
    top_k_rerank: int = Field(default=5, alias="TOP_K_RERANK")
    rrf_k: int = 60
    max_corrective_retries: int = Field(default=2, alias="MAX_CORRECTIVE_RETRIES")
    graph_max_wall_seconds: float = Field(default=45.0, alias="GRAPH_MAX_WALL_SECONDS")

    # Persistence & Security
    data_dir: Path = Field(default=Path(".data"), alias="DATA_DIR")
    admin_token: str = Field(default="", alias="ADMIN_TOKEN")
    auto_live_eval: bool = Field(default=True, alias="AUTO_LIVE_EVAL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    max_query_chars: int = 2000

    # Pricing USD per 1M tokens (documented as of 2026-12-15)
    groq_input_cost_per_1m: float = Field(default=0.59, alias="GROQ_INPUT_COST_PER_1M")
    groq_output_cost_per_1m: float = Field(default=0.79, alias="GROQ_OUTPUT_COST_PER_1M")
    gemini_input_cost_per_1m: float = Field(default=0.15, alias="GEMINI_INPUT_COST_PER_1M")
    gemini_output_cost_per_1m: float = Field(default=0.60, alias="GEMINI_OUTPUT_COST_PER_1M")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "verirag.db"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"

    def model_pricing_usd_per_1m(self) -> Dict[str, Tuple[float, float]]:
        """Return (input_rate, output_rate) in USD per 1M tokens per model."""
        return {
            self.groq_model: (self.groq_input_cost_per_1m, self.groq_output_cost_per_1m),
            self.gemini_model: (self.gemini_input_cost_per_1m, self.gemini_output_cost_per_1m),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return settings
