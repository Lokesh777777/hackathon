import os
from typing import List
from google import genai
from google.genai import types
import config


class GeminiEmbeddings:
    def __init__(self):
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.GEMINI_EMBEDDING_MODEL
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of documents with rate limiting."""
        import time
        embeddings = []
        
        for i, text in enumerate(texts):
            try:
                if i > 0 and i % 10 == 0:
                    time.sleep(0.5)
                
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=config.EMBEDDING_DIMENSION
                    )
                )
                embeddings.append(result.embeddings[0].values)
            except Exception as e:
                print(f"Error embedding document {i}: {e}")
                embeddings.append([0.0] * config.EMBEDDING_DIMENSION)
                time.sleep(1)
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a query."""
        try:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=config.EMBEDDING_DIMENSION
                )
            )
            return result.embeddings[0].values
        except Exception as e:
            print(f"Error embedding query: {e}")
            return [0.0] * config.EMBEDDING_DIMENSION
