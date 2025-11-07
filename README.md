# RAG System - Retrieval-Augmented Generation

A production-ready RAG (Retrieval-Augmented Generation) system built with Streamlit, GroqCloud, and FAISS. This system ingests documents, creates embeddings, stores them in a vector database, and provides intelligent question-answering with source citations.

## 🌟 Features

- **Multi-Format Document Ingestion**: PDF, Markdown, CSV, and web pages
- **Smart Text Chunking**: Configurable token-based chunking with overlap
- **Vector Storage**: FAISS-based vector database with pluggable adapter interface
- **Flexible Embeddings**: Local sentence-transformers (default) with automatic OpenAI fallback
- **GroqCloud LLM Integration**: Fast, cost-effective inference with OpenAI-compatible API
- **Semantic Search**: Top-k retrieval with similarity scoring
- **Source Citations**: Transparent sourcing with confidence scores
- **Incremental Updates**: Timestamp-based change detection and reindexing
- **Interactive UI**: Three-tab Streamlit interface (Ingest, Query, Operations)
- **Observability**: Metrics tracking for ingestion, queries, and latency
- **Production Ready**: Retry logic, error handling, and comprehensive testing

## 🏗️ Architecture

```
┌─────────────┐
│  Documents  │
│ (PDF/Web/   │
│  CSV/MD)    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Ingestion  │
│  & Chunking │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Embedding  │
│   Adapter   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Vector    │
│   Store     │
│  (FAISS)    │
└──────┬──────┘
       │
   ┌───┴────┐
   │        │
   ▼        ▼
Query ─► Retrieval ─► Context
                      Assembly
                         │
                         ▼
                   ┌──────────┐
                   │   Groq   │
                   │   LLM    │
                   └─────┬────┘
                         │
                         ▼
                    Answer +
                    Citations
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- **Groq API key** (required - get from [console.groq.com](https://console.groq.com))
- **OpenAI API key** (required for embeddings fallback - get from [platform.openai.com](https://platform.openai.com))
- **Optional**: sentence-transformers for offline embeddings (see installation below)

### Installation

1. **Clone the repository** (or create on Replit)

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**:

Create a `.env` file or add to Replit Secrets:
```env
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

4. **Run the application**:
```bash
streamlit run app.py --server.port 5000
```

5. **Access the UI**: Navigate to `http://localhost:5000` (or your Replit URL)

## 🔢 Embedding Providers

The system supports two embedding providers with automatic fallback:

### Local Embeddings (Default - Recommended)

**sentence-transformers** is the default provider for offline, cost-free embeddings:

```env
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

**Installation** (if not already installed):
```bash
# On Replit (may have dependency issues in some environments)
# The system will automatically fall back to OpenAI if unavailable

# For local development
pip install sentence-transformers
```

**Advantages**:
- ✅ Completely offline operation
- ✅ No API costs
- ✅ Fast local inference
- ✅ Privacy-preserving (no data sent externally)

### OpenAI Embeddings (Automatic Fallback)

If sentence-transformers is not available, the system automatically falls back to OpenAI:

```env
EMBEDDING_PROVIDER=openai  # Or leave as sentence-transformers for auto-fallback
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_openai_api_key
```

**The UI sidebar shows the active embedding provider** so you always know which backend is being used.

**Manual Override**: Set `EMBEDDING_PROVIDER=openai` to explicitly use OpenAI embeddings.

### Troubleshooting Embeddings

If you see "sentence-transformers not available, falling back to OpenAI embeddings":
1. **For Replit users**: This is normal. The system uses OpenAI embeddings as fallback.
2. **For local users**: Install sentence-transformers: `pip install sentence-transformers`
3. **For offline operation**: Manually install PyTorch and sentence-transformers before running the app.

## 📖 Usage

### Ingest Documents

1. Go to the **Ingest** tab
2. Choose upload method:
   - **File Upload**: PDF, CSV, or Markdown files
   - **Web URL**: Any public webpage
3. Click "Ingest" to process the document

### Query the System

1. Go to the **Query** tab
2. Enter your question in the search box
3. Adjust settings:
   - **Number of results**: How many chunks to retrieve (1-10)
   - **Minimum similarity score**: Threshold for relevance (0.0-1.0)
4. Click "Search" to get your answer with sources

### Monitor Operations

1. Go to the **Operations** tab
2. View system metrics:
   - Total queries and ingestions
   - Average latencies
   - Document counts and sources
3. Operations:
   - **Refresh All Documents**: Re-index all registered documents
   - **Save Vector Store**: Persist changes to disk
   - **Health Check**: System status

## ⚙️ Configuration

Edit environment variables or `.env` file:

```env
# LLM Configuration
GROQ_API_KEY=your_key
GROQ_MODEL=llama-3.3-70b-versatile

# Embedding Configuration
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_key

# Vector Store
VECTOR_STORE_TYPE=faiss
VECTOR_STORE_PATH=./data/vectorstore

# Chunking
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# Retrieval
TOP_K_RESULTS=5
MIN_SIMILARITY_SCORE=0.7
MAX_CONTEXT_TOKENS=4000

# LLM Parameters
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=512

# Retry Logic
RETRY_MAX_ATTEMPTS=3
RETRY_MIN_WAIT=1
RETRY_MAX_WAIT=10
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_rag.py

# Run with verbose output
pytest -v
```

## 📂 Project Structure

```
.
├── app.py                    # Streamlit UI
├── src/
│   ├── __init__.py
│   ├── config.py            # Configuration management
│   ├── embed.py             # Embedding adapters
│   ├── vectorstore.py       # Vector store adapters
│   ├── ingest.py            # Document connectors
│   ├── rag.py               # RAG pipeline & Groq client
│   ├── ops.py               # Metrics & monitoring
│   └── refresh.py           # Incremental updates
├── tests/
│   ├── test_ingest.py
│   ├── test_embed.py
│   ├── test_vectorstore.py
│   └── test_rag.py
├── sample_data/             # Demo documents
│   ├── machine_learning.md
│   ├── rag_systems.md
│   └── vector_databases.md
├── data/                    # Runtime data
│   ├── vectorstore/         # FAISS index
│   ├── temp/                # Temporary uploads
│   ├── metrics.json         # System metrics
│   └── document_registry.json
├── README.md
├── LICENSE
└── requirements.txt
```

## 🔌 API Reference

### GroqCloud LLM Client

```python
from src.rag import GroqLLMClient

client = GroqLLMClient(api_key="your_key", model="llama-3.3-70b-versatile")

# Chat completion
response = client.call_chat(
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.0,
    max_tokens=512
)

# Generate answer with context
answer = client.generate_answer(
    question="What is RAG?",
    context="RAG is Retrieval-Augmented Generation..."
)
```

### RAG Pipeline

```python
from src.rag import RAGPipeline
from src.embed import get_embedding_adapter
from src.vectorstore import get_vector_store

embedding_adapter = get_embedding_adapter()
vector_store = get_vector_store(dimension=1536)

pipeline = RAGPipeline(
    embedding_adapter=embedding_adapter,
    vector_store=vector_store
)

result = pipeline.query(
    question="How does RAG work?",
    top_k=5,
    min_score=0.7
)

print(result['answer'])
print(result['sources'])
```

## 🔐 Security

- **API Keys**: Never commit API keys to version control
- **Environment Variables**: Use `.env` file or Replit Secrets
- **Access Control**: Consider adding authentication for production deployments
- **Data Privacy**: Be mindful of sensitive data in documents

## 📊 Performance Tips

1. **Batch Ingestion**: Ingest multiple documents at once for efficiency
2. **Chunk Size**: Experiment with 200-1000 tokens based on your use case
3. **Top-K**: Use smaller values (3-5) for faster queries
4. **Caching**: Enable caching for frequently asked questions
5. **Index Optimization**: For large datasets, consider more advanced FAISS indexes

## 🛠️ Extending the System

### Add a New Embedding Provider

1. Implement `EmbeddingAdapter` interface in `src/embed.py`
2. Update `get_embedding_adapter()` factory function
3. Add configuration options to `src/config.py`

### Add a New Vector Store

1. Implement `VectorStoreAdapter` interface in `src/vectorstore.py`
2. Update `get_vector_store()` factory function
3. Add any required dependencies to `requirements.txt`

### Add New Document Connectors

1. Create connector class in `src/ingest.py`
2. Implement `ingest()` method returning `List[TextChunk]`
3. Update `DocumentIngestor` to support new file type

## 🐛 Troubleshooting

### "API key not provided" Error
- Ensure `GROQ_API_KEY` and `OPENAI_API_KEY` are set in environment variables
- Check `.env` file is in the project root

### Empty Search Results
- Lower the `MIN_SIMILARITY_SCORE` threshold
- Verify documents are successfully ingested (check Ops tab)
- Ensure question matches document content

### Slow Query Performance
- Reduce `TOP_K_RESULTS`
- Use a smaller embedding model
- Consider GPU acceleration for FAISS

### Memory Issues
- Reduce `CHUNK_SIZE` to create fewer embeddings
- Use FAISS compression/quantization for large datasets
- Process documents in smaller batches

## 📝 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📧 Support

For issues and questions:
- Open an issue on GitHub
- Check existing documentation
- Review sample data for examples

## 🎯 Roadmap

- [ ] Support for Pinecone and Weaviate vector stores
- [ ] Hybrid search (semantic + keyword)
- [ ] Google Drive and Slack connectors
- [ ] Scheduled reindexing with webhooks
- [ ] Advanced observability with Langfuse/OpenTelemetry
- [ ] Multi-user support with authentication
- [ ] Custom embedding model fine-tuning
- [ ] Multimodal support (images, tables)

## 📚 References

- [GroqCloud Documentation](https://console.groq.com/docs)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [Streamlit Documentation](https://docs.streamlit.io)

---

Built with ❤️ using Streamlit, GroqCloud, and FAISS
