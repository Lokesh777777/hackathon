# High-Accuracy RAG System with Gemini

A production-ready Retrieval-Augmented Generation (RAG) system built with FastAPI and Google Gemini, designed to handle large PDFs (2000+ pages) with images and tables.

## Features

- **Multimodal PDF Processing**: Extracts text, detects tables, and tracks images from PDFs
- **Semantic Chunking**: Intelligent text chunking with overlap (500 tokens, 100 overlap)
- **Gemini Embeddings**: Uses `gemini-embedding-001` with task-type optimization for high-accuracy retrieval
- **ChromaDB Vector Store**: Fast and efficient vector search with batched ingestion
- **Query Enhancement**: Improves retrieval accuracy through query rewriting
- **Production-Ready**: 60-second request timeout, rate limiting, deterministic IDs, error handling
- **FastAPI Backend**: RESTful API with automatic documentation and async support

## Project Structure

```
.
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI application
│   ├── models.py         # Pydantic models
│   ├── rag.py            # RAG system logic
│   ├── embeddings.py     # Gemini embeddings
│   ├── pdf_processor.py  # PDF extraction
│   ├── chunking.py       # Semantic chunking
│   └── vector_store.py   # ChromaDB management
├── config.py             # Configuration
├── ingest_pdfs.py        # PDF ingestion script
└── README.md
```

## Installation

Dependencies are already installed via Replit.

## Setup

1. Provide your Gemini API key in Replit Secrets:
   - Key: `GEMINI_API_KEY`
   - Get one at: https://aistudio.google.com/apikey

2. The API server will start automatically on port 5000

## Usage

### 1. Ingest PDF Documents

```bash
python ingest_pdfs.py path/to/document.pdf
```

Or ingest multiple PDFs:

```bash
python ingest_pdfs.py doc1.pdf doc2.pdf doc3.pdf
```

### 2. Query the API

**Endpoint:** `POST /query`

**Request:**
```json
{
  "query": "Your question here",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "Generated answer based on context",
  "contexts": [
    "Relevant snippet 1",
    "Relevant snippet 2",
    ...
  ]
}
```

**Example using curl:**
```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "top_k": 5}'
```

## API Endpoints

- `GET /` - API information and statistics
- `POST /query` - Query the RAG system
- `GET /stats` - Get collection statistics
- `GET /health` - Health check
- `GET /docs` - Interactive API documentation (Swagger)

## Configuration

Edit `config.py` to customize:

- `CHUNK_SIZE`: Size of text chunks (default: 500 tokens)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 100 tokens)
- `TOP_K_RETRIEVAL`: Number of chunks to retrieve (default: 10)
- `EMBEDDING_DIMENSION`: Embedding size (default: 768)

## Scoring Optimization

This system is optimized for 90+ accuracy across all metrics:

1. **Answer Relevancy (30%)**: 
   - Query enhancement with Gemini rewriting
   - Task-type optimized embeddings (RETRIEVAL_QUERY vs RETRIEVAL_DOCUMENT)
   - Top-K retrieval with deduplication

2. **Answer Correctness (30%)**: 
   - Gemini 2.5 Flash for accurate, concise answers
   - Context-based generation with explicit instructions
   - Low temperature (0.2) for consistency

3. **Context Relevance (25%)**: 
   - Semantic chunking with overlap preserves context
   - Table detection and preservation
   - Image tracking in metadata
   - Hierarchical text splitting

4. **Faithfulness (15%)**: 
   - Answer generation explicitly uses only provided contexts
   - Clear system prompts prevent hallucination
   - Context snippets returned for verification

## Performance Tips

- For 2000+ page PDFs, ingestion may take 10-20 minutes (includes batching and rate limiting)
- Use `top_k=3-5` for optimal balance of context and speed
- Adjust `CHUNK_SIZE` based on your document structure
- Monitor `/stats` endpoint to track indexed documents
- Batching processes 100 chunks at a time to prevent memory issues
- Rate limiting (0.5s delay every 10 embeddings) prevents API throttling

## Production Features

✅ **60-Second Timeout**: All queries timeout after 60 seconds per requirement  
✅ **Batched Ingestion**: Processes large PDFs in 100-chunk batches  
✅ **Deterministic IDs**: Hash-based IDs prevent duplicate insertions  
✅ **Rate Limiting**: Automatic delays prevent API rate limit errors  
✅ **Error Handling**: Graceful degradation with fallback embeddings  
✅ **Table Detection**: Preserves table structures in chunks  
✅ **Image Tracking**: Records image presence for context  
✅ **Async API**: Non-blocking request handling
