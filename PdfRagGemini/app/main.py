from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
from app.models import QueryRequest, QueryResponse
from app.rag import RAGSystem
import config

app = FastAPI(
    title="RAG API with Gemini",
    description="High-accuracy RAG system for PDF documents using Gemini embeddings",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_system = RAGSystem()


@app.get("/")
def root():
    """Root endpoint with API information."""
    stats = rag_system.get_stats()
    return {
        "message": "RAG API with Gemini - Ready",
        "version": "1.0.0",
        "stats": stats
    }


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Query the RAG system.
    
    Parameters:
    - query: The question to ask
    - top_k: Number of context snippets to retrieve (default: 5)
    
    Returns:
    - answer: The generated answer
    - contexts: List of relevant context snippets
    """
    try:
        if not request.query or not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        top_k = request.top_k if request.top_k and request.top_k > 0 else 5
        top_k = min(top_k, 10)
        
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(rag_system.query, request.query, top_k),
                timeout=config.API_TIMEOUT
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Query timed out after {config.API_TIMEOUT} seconds"
            )
        
        return QueryResponse(
            answer=result["answer"],
            contexts=result["contexts"]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def get_stats():
    """Get RAG system statistics."""
    return rag_system.get_stats()


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=5000,
        reload=True
    )
