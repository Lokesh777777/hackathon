from typing import List, Dict
import tiktoken
import config


class SemanticChunker:
    """Chunk text using semantic boundaries with overlap."""
    
    def __init__(self, chunk_size: int = config.CHUNK_SIZE, 
                 chunk_overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))
    
    def chunk_text(self, text: str, metadata: Dict | None = None) -> List[Dict]:
        """Chunk text with overlap while preserving context."""
        if metadata is None:
            metadata = {}
        
        separators = ["\n\n", "\n", ". ", " ", ""]
        chunks = self._split_text(text, separators)
        
        result_chunks = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = i
                result_chunks.append({
                    "content": chunk.strip(),
                    "metadata": chunk_metadata
                })
        
        return result_chunks
    
    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using hierarchical separators."""
        if not separators:
            return [text]
        
        separator = separators[0]
        splits = text.split(separator) if separator else [text]
        
        chunks = []
        current_chunk = ""
        
        for split in splits:
            test_chunk = current_chunk + separator + split if current_chunk else split
            
            if self.count_tokens(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                
                if self.count_tokens(split) > self.chunk_size:
                    sub_chunks = self._split_text(split, separators[1:])
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = split
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return self._add_overlap(chunks)
    
    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """Add overlap between consecutive chunks."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i in range(len(chunks)):
            chunk = chunks[i]
            
            if i > 0:
                prev_chunk = chunks[i - 1]
                prev_tokens = self.encoding.encode(prev_chunk)
                
                overlap_tokens = prev_tokens[-self.chunk_overlap:]
                overlap_text = self.encoding.decode(overlap_tokens)
                
                chunk = overlap_text + " " + chunk
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
