from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    gemini_api_key: str = Field(default="", env="GEMINI_API_KEY")
    chunk_size: int = Field(default=450, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=60, env="CHUNK_OVERLAP")
    top_k: int = Field(default=4, env="TOP_K")
    similarity_threshold: float = Field(default=0.3, env="SIMILARITY_THRESHOLD")
    embedding_model: str = Field(default="models/gemini-embedding-001", env="EMBEDDING_MODEL")
    llm_model: str = Field(default="gemini-flash-lite-latest", env="LLM_MODEL")
    chroma_persist_dir: str = Field(default="./data", env="CHROMA_PERSIST_DIR")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
