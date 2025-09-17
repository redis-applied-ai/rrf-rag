"""Auto-seeding utility for healthcare RAG demo."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import redis
from redisvl.index import SearchIndex
from redisvl.schema import IndexSchema
from sentence_transformers import SentenceTransformer

from app.config import config


def load_beir_data() -> Tuple[Dict, Dict, Dict]:
    """Load data using redis_retrieval_optimizer."""
    try:
        from redis_retrieval_optimizer.corpus_processors import eval_beir

        print("Loading BEIR dataset using redis_retrieval_optimizer...")
        beir_dataset_name = "nfcorpus"
        data_folder = "data"

        # Load sample data
        corpus, queries, qrels = eval_beir.get_beir_dataset(beir_dataset_name)
        print(f"Loaded {len(corpus)} documents, {len(queries)} queries")

        return corpus, queries, qrels
    except ImportError as e:
        print(f"Error importing redis_retrieval_optimizer: {e}")
        raise


def create_embeddings(texts: List[str]) -> np.ndarray:
    """Generate embeddings for text list."""
    print("Generating embeddings...")
    embedding_model = SentenceTransformer(config.embedding_model)
    return embedding_model.encode(texts, show_progress_bar=True)


def setup_redis_index() -> SearchIndex:
    """Create Redis search index with vector and text fields."""
    print("Setting up Redis index...")
    schema = IndexSchema.from_dict(
        {
            "index": {
                "name": config.index_name,
                "prefix": config.index_name,
                "storage_type": "hash",
            },
            "fields": [
                {"name": "id", "type": "tag"},
                {"name": "title", "type": "text"},
                {"name": "text", "type": "text"},
                {"name": "url", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": config.vector_dim,
                        "distance_metric": "cosine",
                        "algorithm": "hnsw",
                        "datatype": "float32",
                    },
                },
            ],
        }
    )

    index = SearchIndex(schema)
    index.connect(redis_url=config.redis_url)

    # Drop existing index if it exists
    try:
        index.drop()
        print("Dropped existing index")
    except:
        print("No existing index to drop")

    index.create()
    print("Created new index")
    return index


def check_index_exists() -> bool:
    """Check if the Redis index exists."""
    try:
        # Try to connect to existing index
        index = SearchIndex.from_existing(config.index_name, redis_url=config.redis_url)
        # Test if we can get info about the index
        info = index.info()
        print(
            f"Index '{config.index_name}' exists with {info.get('num_docs', 0)} documents"
        )
        return True
    except Exception as e:
        print(f"Index '{config.index_name}' does not exist or is not accessible: {e}")
        return False


def auto_seed_if_needed() -> bool:
    """Check if index exists, and if not, automatically seed it."""
    print("🔍 Checking if Redis index exists...")

    if check_index_exists():
        print("✅ Index already exists, no seeding needed.")
        return True

    print("🌱 Index not found, starting auto-seeding process...")

    try:
        # Load BEIR data
        corpus, queries, qrels = load_beir_data()

        # Setup Redis index
        index = setup_redis_index()

        # Prepare documents from corpus
        documents = []
        doc_texts = []

        for doc_id, doc_data in corpus.items():
            title = doc_data.get("title", "")
            text = doc_data.get("text", "")
            url = doc_data.get("metadata", {}).get("url", "")

            documents.append(
                {
                    "id": doc_id,
                    "title": title,
                    "text": text,
                    "url": url,
                }
            )

            doc_texts.append(f"{title} {text}")

        print(f"Prepared {len(documents)} documents for indexing")

        # Create embeddings
        embeddings = create_embeddings(doc_texts)

        # Prepare data for loading
        print("Indexing documents in Redis...")
        data_to_load = []
        for i, doc in enumerate(documents):
            data_to_load.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "text": doc["text"],
                    "url": doc["url"],
                    "embedding": embeddings[i].tobytes(),
                }
            )

        # Load data into index
        index.load(data_to_load, id_field="id")

        print(f"✅ Successfully auto-seeded {len(documents)} documents to Redis")
        print(f"Index name: {config.index_name}")
        print(f"Redis URL: {config.redis_url}")

        return True

    except Exception as e:
        print(f"❌ Auto-seeding failed: {str(e)}")
        return False


if __name__ == "__main__":
    auto_seed_if_needed()
