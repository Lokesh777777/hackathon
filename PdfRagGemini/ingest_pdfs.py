#!/usr/bin/env python3
"""
Script to ingest PDF files into the RAG system.
Usage: python ingest_pdfs.py <pdf_path> [<pdf_path2> ...]
"""

import sys
import os
from pathlib import Path
from app.pdf_processor import PDFProcessor
from app.chunking import SemanticChunker
from app.vector_store import VectorStore


def ingest_pdf(pdf_path: str, vector_store: VectorStore):
    """Ingest a single PDF file."""
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        return False
    
    print(f"\n{'='*60}")
    print(f"Processing: {pdf_path}")
    print(f"{'='*60}")
    
    processor = PDFProcessor()
    chunker = SemanticChunker()
    
    print("Extracting text from PDF...")
    documents = processor.extract_text_from_pdf(pdf_path)
    
    if not documents:
        print(f"No text extracted from {pdf_path}")
        return False
    
    print(f"Extracted text from {len(documents)} pages")
    
    all_chunks = []
    for doc in documents:
        cleaned_text = processor.clean_text(doc["content"])
        chunks = chunker.chunk_text(cleaned_text, doc["metadata"])
        all_chunks.extend(chunks)
    
    print(f"Created {len(all_chunks)} chunks")
    
    vector_store.add_documents(all_chunks)
    
    print(f"✓ Successfully ingested {pdf_path}")
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: python ingest_pdfs.py <pdf_path> [<pdf_path2> ...]")
        print("\nExample:")
        print("  python ingest_pdfs.py document.pdf")
        print("  python ingest_pdfs.py doc1.pdf doc2.pdf doc3.pdf")
        print("\nYou can also use wildcards:")
        print("  python ingest_pdfs.py pdfs/*.pdf")
        sys.exit(1)
    
    pdf_paths = sys.argv[1:]
    
    expanded_paths = []
    for path in pdf_paths:
        if '*' in path:
            expanded_paths.extend([str(p) for p in Path('.').glob(path)])
        else:
            expanded_paths.append(path)
    
    if not expanded_paths:
        print("No PDF files found")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"RAG PDF Ingestion System")
    print(f"{'='*60}")
    print(f"Found {len(expanded_paths)} PDF file(s) to process\n")
    
    vector_store = VectorStore()
    
    success_count = 0
    for pdf_path in expanded_paths:
        if ingest_pdf(pdf_path, vector_store):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"Ingestion Complete")
    print(f"{'='*60}")
    print(f"Successfully ingested: {success_count}/{len(expanded_paths)} files")
    
    stats = vector_store.get_collection_stats()
    print(f"Total chunks in database: {stats['total_chunks']}")
    print(f"\nYour RAG system is ready to use!")


if __name__ == "__main__":
    main()
