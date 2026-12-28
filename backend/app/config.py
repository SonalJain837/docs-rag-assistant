from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    api_keys: str = "local-dev-key:demo"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-6"
    voyage_api_key: str = ""
    voyage_model: str = "voyage-3.5-lite"

    max_upload_bytes: int = 10 * 1024 * 1024
    candidate_limit: int = 20
    context_limit: int = 5
    # A passage must share this fraction of the question's terms, or pass the
    # embedder's similarity threshold, before it can support an answer.
    min_term_coverage: float = 0.5

    def workspace_by_key(self) -> dict[str, str]:
        pairs = (item.split(":", 1) for item in self.api_keys.split(",") if ":" in item)
        return {key.strip(): workspace.strip() for key, workspace in pairs if key.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
