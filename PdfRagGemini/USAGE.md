# Usage Guide for RAG System

## Quick Start

### 1. Upload Your PDFs

Place your PDF files in the project directory or any accessible location.

### 2. Ingest Documents

```bash
# Single PDF
python ingest_pdfs.py document.pdf

# Multiple PDFs
python ingest_pdfs.py doc1.pdf doc2.pdf doc3.pdf

# All PDFs in a directory
python ingest_pdfs.py pdfs/*.pdf
```

### 3. Query the System

Once documents are ingested, you can query via:

#### Using curl:
```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main findings?",
    "top_k": 5
  }'
```

#### Using Python:
```python
import requests

response = requests.post(
    "http://localhost:5000/query",
    json={
        "query": "What are the main findings?",
        "top_k": 5
    }
)

result = response.json()
print("Answer:", result["answer"])
print("\nContexts:")
for i, ctx in enumerate(result["contexts"], 1):
    print(f"{i}. {ctx[:200]}...")
```

#### Using JavaScript:
```javascript
fetch('http://localhost:5000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What are the main findings?',
    top_k: 5
  })
})
.then(res => res.json())
.then(data => {
  console.log('Answer:', data.answer);
  console.log('Contexts:', data.contexts);
});
```

## API Endpoints

### POST /query
Query the RAG system with a question.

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
  "answer": "Generated answer based on retrieved context",
  "contexts": [
    "Relevant text snippet 1",
    "Relevant text snippet 2",
    ...
  ]
}
```

**Status Codes:**
- `200`: Success
- `400`: Invalid request (empty query)
- `504`: Timeout (query took >60 seconds)
- `500`: Server error

### GET /
Get API information and statistics.

### GET /stats
Get database statistics (total chunks, collection name).

### GET /health
Health check endpoint.

### GET /docs
Interactive API documentation (Swagger UI).

## Expected Ingestion Times

For reference (may vary based on PDF complexity):

- **100 pages**: ~1-2 minutes
- **500 pages**: ~5-8 minutes
- **1000 pages**: ~10-15 minutes
- **2000+ pages**: ~20-30 minutes

Progress is shown in console with batch updates every 100 chunks.

## Optimizing for Your Use Case

### For Technical Documents (lots of tables/formulas)
```python
# config.py
CHUNK_SIZE = 400  # Smaller chunks preserve table context
CHUNK_OVERLAP = 100
```

### For Narrative Documents (books, reports)
```python
# config.py
CHUNK_SIZE = 600  # Larger chunks for better context
CHUNK_OVERLAP = 150
```

### For Maximum Accuracy (slower)
```python
# config.py
TOP_K_RETRIEVAL = 15  # Retrieve more candidates
```

In `app/rag.py`, adjust temperature:
```python
temperature=0.1  # More deterministic
```

### For Speed (lower accuracy)
```python
# config.py
TOP_K_RETRIEVAL = 5
CHUNK_SIZE = 400
```

## Troubleshooting

### "No chunks in database" Error
- Run `python ingest_pdfs.py <your_pdf.pdf>` first
- Check `/stats` endpoint to verify chunks were added

### Slow Queries
- Reduce `top_k` value (try 3 instead of 5)
- Check if vector database is large (>10k chunks)
- Monitor memory usage

### Timeout Errors
- Complex questions may timeout
- Try breaking into simpler sub-questions
- Reduce `top_k` to speed up retrieval

### Poor Answer Quality
- Increase `top_k` for more context
- Check if relevant documents are ingested
- Verify chunk size matches your document structure
- Try query enhancement by being more specific

## Example Queries

**Good Queries (specific):**
- "What are the three main conclusions in chapter 5?"
- "List the side effects mentioned for Drug X"
- "When should the Tdap booster be administered?"

**Poor Queries (too vague):**
- "Tell me about it"
- "What's important?"
- "Explain"

**Better Queries (provide context):**
- "What is the recommended dosage for adults over 65?"
- "Summarize the methodology section"
- "What are the safety precautions for operation?"
