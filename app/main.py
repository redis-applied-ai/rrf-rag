"""Streamlit demo interface for healthcare RAG."""

import os
from typing import Dict, List

import pandas as pd
import streamlit as st
from redisvl.index import SearchIndex

from app.auto_seed import auto_seed_if_needed
from app.config import config
from app.rag_engine import RAGEngine
from app.rrf_search import RRFSearchEngine


@st.cache_resource
def initialize_system():
    """Initialize the RAG system (cached for performance)."""
    if not config.openai_api_key:
        st.error(
            "OpenAI API key not found. Please set OPENAI_API_KEY environment variable."
        )
        st.stop()

    try:
        with st.spinner("Checking Redis index and auto-seeding if needed..."):
            # Auto-seed if index doesn't exist
            if not auto_seed_if_needed():
                st.error("Failed to initialize or seed the Redis index.")
                st.stop()

            # Connect to Redis index
            index = SearchIndex.from_existing(
                config.index_name, redis_url=config.redis_url
            )

            search_engine = RRFSearchEngine(index)
            rag_engine = RAGEngine(search_engine)

        return {
            "search_engine": search_engine,
            "rag_engine": rag_engine,
        }
    except Exception as e:
        st.error(
            f"""
        Failed to connect to Redis index or auto-seed data.

        Error: {str(e)}

        Please check that:
        1. Redis is running and accessible at {config.redis_url}
        2. The redis_retrieval_optimizer package is installed
        3. You have an internet connection to download BEIR data
        """
        )
        st.stop()


def display_documents(documents: List[Dict], title: str = "Retrieved Documents"):
    """Display retrieved documents in an organized way."""
    if not documents:
        st.warning("No documents retrieved")
        return

    st.subheader(title)

    for i, doc in enumerate(documents, 1):
        with st.expander(f"Document {i}: {doc.get('title', 'Untitled')[:50]}..."):
            st.write(f"**ID:** {doc.get('id', 'N/A')}")
            if doc.get("title"):
                st.write(f"**Title:** {doc['title']}")
            st.write(f"**Content:** {doc.get('text', 'No content')}")
            if doc.get("url"):
                st.write(f"**URL:** {doc['url']}")


def main():
    """Main Streamlit application."""
    st.set_page_config(page_title="Healthcare RAG Demo", page_icon="🏥", layout="wide")

    st.title("🏥 Healthcare RAG Demo with Redis & RRF")
    st.markdown(
        "*Demonstrating RRF search with Reciprocal Rank Fusion for healthcare queries*"
    )

    # Initialize system
    system = initialize_system()
    search_engine = system["search_engine"]
    rag_engine = system["rag_engine"]

    # Sidebar for configuration
    st.sidebar.header("Configuration")

    # Search method toggle in sidebar
    st.sidebar.subheader("Search Method")
    use_rrf = st.sidebar.toggle(
        "Use RRF Search",
        value=True,
        help="Toggle between RRF search and simple vector search",
    )

    search_method_display = "RRF" if use_rrf else "Vector Only"
    st.sidebar.info(f"Current method: **{search_method_display}**")

    # Search parameters (only show RRF params when RRF is enabled)
    if use_rrf:
        st.sidebar.subheader("RRF Parameters")
        alpha = st.sidebar.slider(
            "Vector Weight (α)",
            0.0,
            1.0,
            0.7,
            0.1,
            help="Weight for vector search in RRF fusion",
        )
        k = st.sidebar.slider(
            "RRF k-parameter",
            20,
            100,
            60,
            10,
            help="Higher k = less aggressive ranking",
        )
    else:
        # Default values when not using RRF
        alpha = 0.7
        k = 60

    num_docs = st.sidebar.slider(
        "Context Documents", 1, 10, 5, help="Number of documents to retrieve for RAG"
    )

    # Model selection
    model = st.sidebar.selectbox("OpenAI Model", ["gpt-4", "gpt-4-turbo"])

    # Example queries
    st.sidebar.subheader("Example Queries")
    example_queries = [
        "What are the effects of statins on breast cancer?",
        "How does phosphorus affect cardiovascular health?",
        "What is the relationship between diet and asthma?",
        "What foods help prevent cancer?",
        "How does methylmercury affect child development?",
    ]

    selected_example = st.sidebar.selectbox("Choose example:", [""] + example_queries)

    # Main interface
    query = st.text_input(
        "Enter your healthcare question:",
        value=selected_example if selected_example else "",
        placeholder="e.g., What are the health effects of high phosphorus intake?",
    )

    if query:
        st.header("🤖 RAG Response")

        # Determine search method based on toggle
        search_method = "rrf" if use_rrf else "vector"

        with st.spinner("Generating answer..."):
            if use_rrf:
                result = rag_engine.answer_query(
                    query=query,
                    search_method="rrf",
                    alpha=alpha,
                    k=k,
                    num_context_docs=num_docs,
                    model=model,
                )
            else:
                result = rag_engine.answer_query(
                    query=query,
                    search_method="vector",
                    num_context_docs=num_docs,
                    model=model,
                )

        # Display response
        st.markdown("### Answer")
        st.write(result["response"])

        # Display metadata and timing
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Documents Used", result["num_documents"])
        with col2:
            st.metric("Search Method", result["search_method"].title())
        with col3:
            if "timing" in result:
                st.metric("Search Time", f"{result['timing']['search_time']:.2f}s")
            else:
                st.metric("Search Time", "N/A")
        with col4:
            if "timing" in result:
                st.metric("LLM Time", f"{result['timing']['llm_time']:.2f}s")
            else:
                st.metric("LLM Time", "N/A")

        # Additional timing info
        col1, col2 = st.columns(2)
        with col1:
            if "timing" in result:
                st.metric("Total Time", f"{result['timing']['total_time']:.2f}s")
            else:
                st.metric("Total Time", "N/A")
        with col2:
            st.metric("Model", result["metadata"]["model"])

        # Display source documents
        display_documents(result["documents"], "Source Documents")

        # Additional analysis section (only show for RRF)
        if use_rrf:
            with st.expander("🔧 RRF Parameter Analysis"):
                st.subheader("Parameter Impact")

                if st.button("Test Different Alpha Values"):
                    alphas = [0.3, 0.5, 0.7, 0.9]
                    alpha_results = []

                    for test_alpha in alphas:
                        test_results = search_engine.search(
                            query, method="rrf", alpha=test_alpha, k=k, num_results=3
                        )
                        alpha_results.append(
                            {
                                "Alpha": test_alpha,
                                "Results": len(test_results),
                                "Top Result": (
                                    test_results[0].get("title", "N/A")[:50]
                                    if test_results
                                    else "None"
                                ),
                            }
                        )

                    df = pd.DataFrame(alpha_results)
                    st.dataframe(df, use_container_width=True)

    # Footer with dataset info
    st.markdown("---")
    st.markdown(
        """
    **Dataset:** NFCorpus (3,600+ nutrition and medical research documents)
    **Search Methods:** Vector similarity + BM25 text search with RRF fusion
    **Model:** Sentence Transformers + OpenAI GPT
    """
    )


if __name__ == "__main__":
    main()
