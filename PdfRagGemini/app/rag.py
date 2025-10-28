from typing import List, Dict, Any
from google import genai
from google.genai import types
import config
from app.vector_store import VectorStore


class RAGSystem:
    """Retrieval-Augmented Generation system using Gemini."""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.generation_model = config.GEMINI_GENERATION_MODEL
    
    def enhance_query(self, query: str) -> str:
        """Enhance query for better retrieval."""
        try:
            prompt = f"""Rewrite this query to be more specific and searchable for a document retrieval system.
Keep it concise and focused on key concepts.

Original query: {query}

Rewritten query:"""
            
            response = self.client.models.generate_content(
                model=self.generation_model,
                contents=prompt
            )
            
            enhanced = response.text.strip() if response.text else query
            return enhanced if len(enhanced) > 10 else query
        except:
            return query
    
    def retrieve_contexts(self, query: str, top_k: int = 5) -> List[str]:
        """Retrieve relevant contexts from vector store."""
        enhanced_query = self.enhance_query(query)
        
        results = self.vector_store.search(enhanced_query, top_k=config.TOP_K_RETRIEVAL)
        
        contexts = []
        seen_contents = set()
        
        for doc, metadata, distance in zip(
            results["documents"],
            results["metadatas"],
            results["distances"]
        ):
            if doc not in seen_contents and len(contexts) < top_k:
                contexts.append(doc)
                seen_contents.add(doc)
        
        return contexts
    
    def generate_answer(self, query: str, contexts: List[str]) -> str:
        """Generate answer using retrieved contexts."""
        if not contexts:
            return "I don't have enough information to answer this question based on the provided documents."
        
        context_text = "\n\n".join([
            f"Context {i+1}:\n{ctx}"
            for i, ctx in enumerate(contexts)
        ])
        
        prompt = f"""You are a helpful assistant that answers questions based on provided context.
Use ONLY the information from the contexts below to answer the question.
Be concise, accurate, and specific.
If the contexts don't contain enough information, say so.

Contexts:
{context_text}

Question: {query}

Answer:"""
        
        try:
            response = self.client.models.generate_content(
                model=self.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=1024,
                )
            )
            
            answer = response.text.strip() if response.text else "Unable to generate answer."
            return answer
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "An error occurred while generating the answer."
    
    def query(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """Complete RAG query pipeline."""
        contexts = self.retrieve_contexts(query, top_k)
        answer = self.generate_answer(query, contexts)
        
        return {
            "answer": answer,
            "contexts": contexts
        }
    
    def get_stats(self) -> Dict:
        """Get RAG system statistics."""
        return self.vector_store.get_collection_stats()
