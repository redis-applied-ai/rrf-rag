"""RAG engine with OpenAI integration."""

import time
from typing import Dict, List, Optional

import openai

from app.config import config
from app.rrf_search import RRFSearchEngine


class RAGEngine:
    """RAG pipeline combining RRF search with OpenAI generation."""

    def __init__(self, search_engine: RRFSearchEngine):
        self.search_engine = search_engine
        self.openai_client = openai.OpenAI(api_key=config.openai_api_key)

        self.system_prompt = """You are a healthcare AI assistant specializing in nutrition and medical research.
You provide accurate, evidence-based responses using the provided research documents.

Guidelines:
- Base your answers strictly on the provided context
- Include specific citations with document IDs
- Acknowledge limitations when context is insufficient
- Focus on factual medical/nutritional information
- Avoid making definitive medical recommendations"""

    def retrieve_context(
        self,
        query: str,
        method: str = "rrf",
        alpha: float = 0.7,
        k: int = 60,
        num_results: int = 5,
    ) -> tuple[List[Dict], float]:
        """Retrieve relevant documents for the query with timing."""
        start_time = time.time()
        documents = self.search_engine.search(
            query=query, method=method, alpha=alpha, k=k, num_results=num_results
        )
        search_time = time.time() - start_time
        return documents, search_time

    def format_context(self, documents: List[Dict]) -> str:
        """Format retrieved documents as context for the LLM."""
        if not documents:
            return "No relevant documents found."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            title = doc.get("title", "Untitled")
            text = doc.get("text", "")
            doc_id = doc.get("id", f"doc_{i}")

            # Truncate long documents
            if len(text) > 500:
                text = text[:500] + "..."

            context_parts.append(
                f"Document {i} (ID: {doc_id}):\nTitle: {title}\nContent: {text}\n"
            )

        return "\n".join(context_parts)

    async def generate_response(
        self,
        query: str,
        context: str,
        model: str = "gpt-3.5-turbo",
        max_tokens: int = 500,
    ) -> str:
        """Generate response using OpenAI."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""
Context Documents:
{context}

Question: {query}

Please provide a comprehensive answer based on the provided context documents. Include citations using document IDs.
""",
            },
        ]

        try:
            response = await self.openai_client.chat.completions.acreate(
                model=model, messages=messages, max_tokens=max_tokens, temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def generate_response_sync(
        self,
        query: str,
        context: str,
        model: str = "gpt-3.5-turbo",
        max_tokens: int = 500,
    ) -> tuple[str, float]:
        """Synchronous version of generate_response with timing."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""
Context Documents:
{context}

Question: {query}

Please provide a comprehensive answer based on the provided context documents. Include citations using document IDs.
""",
            },
        ]

        try:
            start_time = time.time()
            response = self.openai_client.chat.completions.create(
                model=model, messages=messages, max_tokens=max_tokens, temperature=0.1
            )
            llm_time = time.time() - start_time
            return response.choices[0].message.content, llm_time
        except Exception as e:
            return f"Error generating response: {str(e)}", 0.0

    def answer_query(
        self,
        query: str,
        search_method: str = "rrf",
        alpha: float = 0.7,
        k: int = 60,
        num_context_docs: int = 5,
        model: str = "gpt-3.5-turbo",
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve context + generate response.

        Returns:
            Dictionary with query, documents, context, response, timing, and metadata
        """
        # Retrieve relevant documents with timing
        documents, search_time = self.retrieve_context(
            query=query,
            method=search_method,
            alpha=alpha,
            k=k,
            num_results=num_context_docs,
        )

        # Format context
        context = self.format_context(documents)

        # Generate response with timing
        response, llm_time = self.generate_response_sync(
            query=query, context=context, model=model
        )

        return {
            "query": query,
            "documents": documents,
            "context": context,
            "response": response,
            "search_method": search_method,
            "num_documents": len(documents),
            "timing": {
                "search_time": search_time,
                "llm_time": llm_time,
                "total_time": search_time + llm_time,
            },
            "metadata": {"alpha": alpha, "k": k, "model": model},
        }
