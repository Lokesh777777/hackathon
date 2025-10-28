import chromadb
from chromadb.config import Settings
from typing import List, Dict
import config
from app.embeddings import GeminiEmbeddings


class VectorStore:
    """Manage ChromaDB vector store for document retrieval."""
    
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        self.embeddings = GeminiEmbeddings()
        self.collection = None
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or get existing collection."""
        try:
            self.collection = self.client.get_collection(
                name=config.CHROMA_COLLECTION_NAME
            )
            print(f"Loaded existing collection: {config.CHROMA_COLLECTION_NAME}")
        except:
            self.collection = self.client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Created new collection: {config.CHROMA_COLLECTION_NAME}")
    
    def add_documents(self, chunks: List[Dict]):
        """Add document chunks to vector store with batching."""
        if not chunks:
            return
        
        documents = [chunk["content"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        
        batch_size = 100
        total_added = 0
        
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            
            print(f"Generating embeddings for batch {i//batch_size + 1} ({len(batch_docs)} chunks)...")
            batch_embeddings = self.embeddings.embed_documents(batch_docs)
            
            import hashlib
            import json
            import time
            batch_ids = [
                f"doc_{hashlib.sha256((json.dumps(meta, sort_keys=True) + doc[:100]).encode()).hexdigest()[:16]}"
                for doc, meta in zip(batch_docs, batch_metas)
            ]
            
            print(f"Adding batch to vector store...")
            try:
                self.collection.add(
                    documents=batch_docs,
                    embeddings=batch_embeddings,
                    metadatas=batch_metas,
                    ids=batch_ids
                )
            except Exception as e:
                if "already exists" in str(e).lower() or "duplicate" in str(e).lower():
                    print(f"Skipping batch with duplicate IDs (documents already indexed)")
                    for doc_id, doc, emb, meta in zip(batch_ids, batch_docs, batch_embeddings, batch_metas):
                        try:
                            self.collection.add(
                                documents=[doc],
                                embeddings=[emb],
                                metadatas=[meta],
                                ids=[doc_id]
                            )
                        except:
                            pass
                else:
                    raise e
            
            total_added += len(batch_docs)
            print(f"Progress: {total_added}/{len(documents)} chunks added")
        
        print(f"Successfully added {len(documents)} chunks. Total: {self.collection.count()}")
    
    def search(self, query: str, top_k: int = 5) -> Dict:
        """Search for relevant documents."""
        query_embedding = self.embeddings.embed_query(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count())
        )
        
        return {
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else []
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": config.CHROMA_COLLECTION_NAME
        }
    
    def reset_collection(self):
        """Reset the collection (delete all documents)."""
        self.client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        self._initialize_collection()
        print("Collection reset successfully")
