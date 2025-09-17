"""Hybrid search implementation with RRF (Reciprocal Rank Fusion)."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from redisvl.index import SearchIndex
from redisvl.query import TextQuery, VectorQuery
from sentence_transformers import SentenceTransformer

from app.config import config


def fuse_rankings_rrf(*ranked_lists, weights=None, k=60):
    """
    Perform Weighted Reciprocal Rank Fusion on N number of ordered lists.
    """
    item_scores = {}

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    else:
        assert len(weights) == len(
            ranked_lists
        ), "Number of weights must match number of ranked lists"

    for ranked_list, weight in zip(ranked_lists, weights):
        for rank, item in enumerate(ranked_list, start=1):
            if item not in item_scores:
                item_scores[item] = 0
            item_scores[item] += weight * (1 / (rank + k))

    # Sort items by their weighted RRF scores in descending order
    return [
        item
        for item, score in sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
    ]


class RRFSearchEngine:
    """RRF search combining vector similarity and full-text search with Reciprocal Rank Fusion."""

    def __init__(self, index: SearchIndex):
        self.index = index
        self.embedding_model = SentenceTransformer(config.embedding_model)

    def make_vector_query(self, user_query: str, num_results: int) -> VectorQuery:
        """Generate a Redis vector query given user query string."""
        vector = self.embedding_model.encode([user_query])[0].tobytes()
        query = VectorQuery(
            vector=vector,
            vector_field_name="embedding",
            num_results=num_results,
            return_fields=["id", "title", "text", "url"],
        )
        return query

    def make_text_query(self, user_query: str, num_results: int) -> TextQuery:
        """Generate a Redis full-text query given a user query string."""
        return TextQuery(
            text=user_query,
            text_field_name="text",
            text_scorer="BM25",
            num_results=num_results,
            return_fields=["id", "title", "text", "url"],
        )

    def weighted_rrf(
        self,
        user_query: str,
        alpha: float = 0.7,
        num_results: int = 10,
        k: int = 60,
    ) -> List[Dict]:
        """Implemented client-side RRF after querying from Redis."""
        # Create queries
        vector_query = self.make_vector_query(user_query, num_results)
        text_query = self.make_text_query(user_query, num_results)

        # Run queries individually
        vector_query_results = self.index.query(vector_query)
        text_query_results = self.index.query(text_query)

        # Extract IDs from results
        vector_ids = [doc["id"] for doc in vector_query_results]
        text_ids = [doc["id"] for doc in text_query_results]

        # Apply RRF
        fused_ids = fuse_rankings_rrf(
            vector_ids, text_ids, weights=[alpha, 1 - alpha], k=k
        )

        # Get top results and full documents
        top_ids = fused_ids[:num_results]
        return [
            doc
            for doc in vector_query_results + text_query_results
            if doc["id"] in top_ids
        ][:num_results]

    def search(
        self,
        query: str,
        method: str = "hybrid",
        alpha: float = 0.7,
        k: int = 60,
        num_results: int = 10,
    ) -> List[Dict]:
        """
        Universal search interface.

        Args:
            query: Search query
            method: "vector", "text", or "rrf"
            alpha: RRF weight for vector search (rrf only)
            k: RRF parameter (rrf only)
            num_results: Number of results to return

        Returns:
            List of document dictionaries
        """
        if method == "vector":
            vector_query = self.make_vector_query(query, num_results)
            return self.index.query(vector_query)
        elif method == "text":
            text_query = self.make_text_query(query, num_results)
            return self.index.query(text_query)
        elif method == "rrf":
            return self.weighted_rrf(query, alpha, num_results, k)
        else:
            raise ValueError(f"Unknown search method: {method}")
