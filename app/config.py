"""Configuration management for healthcare RAG demo."""

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # OpenAI
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    # Redis
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379")

    # Embeddings
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_dim: int = int(os.getenv("VECTOR_DIM", "384"))

    # Index
    index_name: str = os.getenv("INDEX_NAME", "healthcare_rag")

    # Data paths
    corpus_path: str = "beir_datasets/nfcorpus/corpus.jsonl"
    queries_path: str = "beir_datasets/nfcorpus/queries.jsonl"
    qrels_path: str = "beir_datasets/nfcorpus/qrels"

    # Search parameters
    default_k: int = 60
    default_alpha: float = 0.7
    max_results: int = 10

    def get_redis_connection_params(self):
        """Get Redis connection parameters from REDIS_URL."""
        parsed = urlparse(self.redis_url)
        return {
            "host": parsed.hostname or "localhost",
            "port": parsed.port or 6379,
            "password": parsed.password or None,
            "decode_responses": False,  # Keep as bytes to handle embeddings
        }


config = Config()
