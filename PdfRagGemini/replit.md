# RAG System with Gemini

## Project Overview

High-accuracy Retrieval-Augmented Generation (RAG) system built with FastAPI and Google Gemini. Designed to handle large PDFs (2000+ pages) with multimodal content including text, tables, and images.

## Current State

**Status**: Production-ready RAG system with FastAPI backend

**Key Components**:
- FastAPI web server with async query endpoint
- ChromaDB vector database for document storage
- Gemini embeddings (gemini-embedding-001) for high-accuracy retrieval
- Semantic chunking with overlap (500 tokens, 100 overlap)
- Query enhancement using Gemini for better retrieval
- Batched PDF ingestion with rate limiting
- 60-second request timeout handling

## Recent Changes (October 28, 2025)

### Architecture
- Created modular structure: embeddings, PDF processing, chunking, vector store, RAG logic
- Implemented FastAPI with async support
- Added ChromaDB for persistent vector storage
- Integrated Gemini API for embeddings and generation

### Production Features
- 60-second timeout on all queries (asyncio.wait_for)
- Batched embedding generation (100 chunks per batch)
- Rate limiting to prevent API throttling (0.5s delay every 10 requests)
- Deterministic hash-based IDs with duplicate handling
- Table detection and preservation in PDF processing
- Image tracking in document metadata
- Error handling with graceful degradation

### Performance Optimizations
- Query enhancement for better retrieval
- Task-type optimized embeddings (RETRIEVAL_QUERY vs RETRIEVAL_DOCUMENT)
- Deduplication of retrieved contexts
- Low temperature (0.2) for consistent answers

## Project Structure

```
app/
  __init__.py
  main.py              # FastAPI application with /query endpoint
  models.py            # Pydantic request/response models
  rag.py               # RAG system orchestration
  embeddings.py        # Gemini embedding wrapper with rate limiting
  pdf_processor.py     # PDF text extraction with table detection
  chunking.py          # Semantic chunking with overlap
  vector_store.py      # ChromaDB management with batching
  image_processor.py   # Image description (optional, for future use)

config.py              # Configuration constants
ingest_pdfs.py         # CLI script to ingest PDF files
README.md              # User documentation
USAGE.md               # Detailed usage guide
```

## User Preferences

None specified yet.

## API Endpoints

- `POST /query` - Query the RAG system (60s timeout)
- `GET /` - API info and statistics
- `GET /stats` - Database statistics
- `GET /health` - Health check
- `GET /docs` - Interactive API documentation

## How to Use

1. **Ingest PDFs**:
   ```bash
   python ingest_pdfs.py document.pdf
   ```

2. **Query the system**:
   ```bash
   curl -X POST http://localhost:5000/query \
     -H "Content-Type: application/json" \
     -d '{"query": "Your question", "top_k": 5}'
   ```

## Scoring Targets

Optimized for 90+ accuracy on:
1. **Answer Relevancy (30%)**: Query enhancement + task-type embeddings
2. **Answer Correctness (30%)**: Gemini 2.5 Flash with context-based generation
3. **Context Relevance (25%)**: Semantic chunking + table detection
4. **Faithfulness (15%)**: Answers based only on retrieved contexts

## Dependencies

Core:
- fastapi, uvicorn - Web framework
- chromadb - Vector database
- google-genai - Gemini API client
- pypdf - PDF text extraction
- tiktoken - Token counting
- pillow - Image processing
- pytesseract - OCR (optional)

## Known Limitations

- Image description not fully integrated (ImageProcessor exists but not used in main pipeline)
- Table extraction is heuristic-based (looks for structure patterns)
- Large PDFs (2000+ pages) take 10-20 minutes to ingest
- Single-threaded ingestion (sequential processing)

## Next Steps for User

1. Upload PDF files to ingest
2. Run ingestion: `python ingest_pdfs.py <pdf_path>`
3. Query the system via POST /query endpoint
4. Monitor accuracy metrics and adjust configuration if needed
5. Scale ingestion with multiple workers if processing many PDFs
