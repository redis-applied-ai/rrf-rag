# Healthcare RAG Demo with Redis & RRF

A production-ready healthcare RAG (Retrieval Augmented Generation) system demonstrating advanced hybrid search with Reciprocal Rank Fusion (RRF) using Redis as the vector database.

## Features

- **Hybrid Search**: Combines vector similarity and full-text search using RRF
- **Healthcare Domain**: Specialized for nutrition and medical research queries
- **Performance Metrics**: Comprehensive evaluation with redis-retrieval-optimizer
- **Interactive Demo**: Streamlit web interface with real-time comparisons
- **Production Ready**: Clean architecture with proper dependency management

## Quick Start

### Prerequisites

- Python 3.11+
- Redis Stack server
- OpenAI API key

### Installation

1. **Clone and setup**:
```bash
git clone <repository>
cd rrf-rag
```

2. **Install with uv**:
```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync
```

3. **Setup Redis Stack**:
```bash
# Using Docker (recommended)
docker run -d --name redis-stack -p 6379:6379 redis/redis-stack-server:latest

# Or install locally - see https://redis.io/docs/getting-started/install-stack/
```

4. **Configure environment**:
```bash
# Copy environment template  
cp env.example .env

# Edit .env with your credentials
OPENAI_API_KEY=your_key_here
REDIS_URL=redis://localhost:6379

# Test your setup
python test_setup.py
```

### Run the Demo

```bash
# First, seed the data into Redis (one-time setup)
uv run python seed.py

# Then run the Streamlit demo
uv run streamlit run run_streamlit.py
```

Visit `http://localhost:8501` to access the demo.

## Docker Setup (Recommended)

For the easiest setup, use Docker Compose which includes Redis and the application:

```bash
# Clone the repository
git clone <repository-url>
cd rrf-rag

# Copy and edit environment file
cp env.example .env
# Edit .env with your OpenAI API key

# Start services (Redis + App)
docker compose up -d

# Seed the data (one-time setup)
uv run python seed.py

# Access the application at http://localhost:8501
# Redis web interface available at http://localhost:8001
```

To stop the services:
```bash
docker compose down
```

To rebuild after code changes:
```bash
docker compose up -d --build
```

## Usage

### Basic RAG Queries

Ask healthcare questions and get AI responses with source citations:

```
"What are the effects of statins on breast cancer?"
"How does phosphorus affect cardiovascular health?"
"What foods help prevent asthma?"
```

### Search Method Comparison

Compare three search strategies:
- **Vector**: Semantic similarity using embeddings
- **Text**: BM25 full-text search
- **Hybrid**: RRF fusion of both methods

### Parameter Tuning

Adjust RRF parameters in the sidebar:
- **Alpha (α)**: Weight for vector vs text search (0.0-1.0)
- **k-parameter**: RRF fusion aggressiveness (20-100)

## Architecture

```
app/
├── config.py          # Configuration management
├── rrf_search.py      # RRF implementation & search engine
├── rag_engine.py      # RAG pipeline with OpenAI
└── main.py           # Streamlit interface

seed.py               # Data loading script
docker-compose.yml    # Docker orchestration
Dockerfile           # Application container
```

## Dataset

**NFCorpus**: 3,600+ nutrition and medical research documents
- Medical research abstracts from PubMed
- Nutrition articles from NutritionFacts.org
- 323 test queries with relevance judgments
- Ideal for healthcare AI demonstrations

## Configuration

Key settings in `app/config.py`:

```python
# Redis connection
redis_url = "redis://localhost:6379"

# Search parameters
default_k: int = 60          # RRF k-parameter
default_alpha: float = 0.7   # Vector search weight
max_results: int = 10        # Maximum results returned

# Model settings
embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
vector_dim = 384
```

## Development

### Project Structure

- **Clean separation**: Data loading, search, RAG, and UI in separate modules
- **Type hints**: Full type annotations for better code quality
- **Error handling**: Graceful degradation and informative error messages
- **Caching**: Streamlit caching for expensive operations

### Adding New Features

1. **New search methods**: Extend `RRFSearchEngine.search()`
2. **Different models**: Modify embedding model in `config.py`
3. **Custom datasets**: Modify `seed.py` for new data sources


## Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

# Install uv
RUN pip install uv

# Copy project
COPY . /app
WORKDIR /app

# Install dependencies
RUN uv sync --locked

# Run app
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Environment Variables

Required for production:
```bash
OPENAI_API_KEY=your_production_key
REDIS_URL=redis://user:password@your_redis_host:6379
```

### Scaling Considerations

- **Redis clustering**: For larger datasets
- **Async processing**: For high-throughput scenarios  
- **Model optimization**: GPU acceleration for embeddings
- **Caching layers**: Redis for response caching

## Technical Details

### RRF Implementation

Reciprocal Rank Fusion combines rankings from multiple search methods:

```python
def fuse_rankings_rrf(*ranked_lists, weights=None, k=60):
    score = sum(weight / (k + rank) for weight, rank in zip(weights, ranks))
```

### Search Pipeline

1. **Vector Search**: Query → Embedding → Cosine similarity → Ranked results
2. **Text Search**: Query → BM25 scoring → Ranked results  
3. **RRF Fusion**: Combine rankings → Final ranked list
4. **RAG Generation**: Retrieve docs → Format context → Generate response

## Troubleshooting

### Common Issues

**Redis connection failed**:
```bash
# Check Redis is running
redis-cli ping

# Verify Redis connection in .env
REDIS_URL=redis://localhost:6379
```

**OpenAI API errors**:
- Verify API key in `.env`
- Check API quota/billing
- Try different model (`gpt-3.5-turbo` vs `gpt-4`)

**Slow performance**:
- Reduce number of context documents
- Use smaller embedding model
- Enable Redis persistence

### Performance Tuning

- **Embedding model**: Balance speed vs quality
- **Context size**: More docs = better context but slower generation
- **RRF parameters**: Tune α and k for your use case
- **Redis optimization**: Use appropriate data structures and indexing

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create feature branch
3. Follow existing code style (black + isort)
4. Add tests for new functionality
5. Submit pull request

---

**Built with**: Redis • OpenAI • Streamlit • sentence-transformers • uv
