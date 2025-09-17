"""Seed script to load NFCorpus data into Redis for healthcare RAG demo."""

import json
from pathlib import Path

import numpy as np
import redis
from redisvl.index import SearchIndex
from redisvl.schema import IndexSchema
from sentence_transformers import SentenceTransformer

from app.config import config


def load_corpus():
    """Load corpus documents from JSONL."""
    print("Loading corpus documents...")
    documents = []
    with open(config.corpus_path, "r") as f:
        for line in f:
            doc = json.loads(line.strip())
            documents.append(
                {
                    "id": doc["_id"],
                    "title": doc.get("title", ""),
                    "text": doc["text"],
                    "url": doc.get("metadata", {}).get("url", ""),
                }
            )
    print(f"Loaded {len(documents)} documents")
    return documents


def create_embeddings(texts):
    """Generate embeddings for text list."""
    print("Generating embeddings...")
    embedding_model = SentenceTransformer(config.embedding_model)
    return embedding_model.encode(texts, show_progress_bar=True)


def setup_redis_index():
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


def seed_data():
    """Main function to seed all data into Redis."""
    print("🌱 Starting data seeding process...")

    # Load documents
    documents = load_corpus()

    # Setup Redis index
    index = setup_redis_index()

    # Create embeddings
    doc_texts = [f"{doc['title']} {doc['text']}" for doc in documents]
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

    print(f"✅ Successfully seeded {len(documents)} documents to Redis")
    print(f"Index name: {config.index_name}")
    print(f"Redis URL: {config.redis_url}")
    print("\nYou can now run the app with: uv run streamlit run run_streamlit.py")


if __name__ == "__main__":
    seed_data()
