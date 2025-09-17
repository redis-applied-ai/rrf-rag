# Healthcare RAG Demo with Redis & RRF

A healthcare RAG (Retrieval Augmented Generation) system demonstrating advanced hybrid search with Reciprocal Rank Fusion (RRF) using Redis as the vector database.

## Data

This example uses the [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) dataset for Medical Information Retrieval as the data loaded into the RAG system.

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

2. **Configure environment**:
```bash
# Copy environment template  
cp env.example .env

# Edit .env with your credentials
OPENAI_API_KEY=your_key_here
REDIS_URL=redis://localhost:6379
```

3. **Start everything**:
```bash
docker compose up
```

That's it! The application will automatically:
- Build the Docker images  
- Start Redis with RedisInsight
- Check if data exists in Redis
- Download and seed the NFCorpus dataset if needed  
- Start the Streamlit interface at http://localhost:8501

### Access the Application

**Demo Interface**: Visit `http://localhost:8501` to access the Streamlit demo

![Demo Interface](./resources/ui_example.png)

**Database GUI**: Visit `http://localhost:8001` to access the RedisInsight interface

![Database Interface](./resources/db_example.png)

### Auto-Seeding

The application automatically handles data management:
- **First Run**: Downloads NFCorpus dataset using `redis_retrieval_optimizer`
- **Subsequent Runs**: Detects existing data and skips seeding
- **Manual Reset**: Use `docker compose down -v` to clear data and re-seed

The seeding process is completely automated - no manual scripts needed!


### Managing Services

**Stop services**:
```bash
docker compose down
```

**Rebuild after code changes**:
```bash
docker compose up -d --build
```

## Usage

### Basic RAG Queries

Ask healthcare questions and get AI responses with source citations:

- "What are the effects of statins on breast cancer?"
- "How does phosphorus affect cardiovascular health?"
- "What foods help prevent asthma?"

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
```
app/
├── config.py          # Configuration management
├── auto_seed.py       # Auto-seeding with BEIR data
├── rrf_search.py      # RRF implementation & search engine
├── rag_engine.py      # RAG pipeline with OpenAI
└── main.py            # Streamlit interface
```

seed.py                # Data loading script
docker-compose.yml     # Docker orchestration
Dockerfile             # Application container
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

## Evaluation

In this repo you will see a folder for `evaluation/`. In this folder we include a `grid_study` from the [redis-retrieval-optimizer](https://pypi.org/project/redis-retrieval-optimizer/). This is a helper package to help you quickly evaluate the tradeoffs in app memory, accuracy, and speed with the retrieval aspects of RAG.

This package can be used on your own custom data to maximize performance and you can see an example of how to implement that [here](https://github.com/redis-applied-ai/redis-retrieval-optimizer/blob/main/docs/examples/grid_study/01_custom_grid_study.ipynb)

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

### Environment Variables

Required for production:
```bash
OPENAI_API_KEY=your_production_key
REDIS_URL=redis://user:password@your_redis_host:6379
```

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
