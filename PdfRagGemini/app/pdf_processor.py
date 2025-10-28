from pypdf import PdfReader
from typing import List, Dict, Any
import re


class PDFProcessor:
    """Process PDF files and extract text, tables, and images."""
    
    def __init__(self):
        pass
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract text from PDF file with metadata and table detection."""
        try:
            reader = PdfReader(pdf_path)
            documents = []
            
            for page_num, page in enumerate(reader.pages):
                try:
                    text = page.extract_text()
                    images = getattr(page, 'images', [])
                    
                    if not text or not text.strip():
                        if images:
                            cleaned_text = f"[IMAGE-ONLY PAGE - Contains {len(images)} image(s). Page {page_num + 1} from {pdf_path}]"
                            documents.append({
                                "content": cleaned_text,
                                "metadata": {
                                    "source": pdf_path,
                                    "page": page_num + 1,
                                    "total_pages": len(reader.pages),
                                    "has_images": True,
                                    "has_tables": False,
                                    "page_type": "image_only"
                                }
                            })
                        continue
                    
                    cleaned_text = self.clean_text(text)
                    
                    table_text = self.extract_tables_info(text)
                    if table_text:
                        cleaned_text = cleaned_text + "\n\n[TABLE CONTENT]\n" + table_text
                    
                    if images:
                        cleaned_text += f"\n\n[PAGE CONTAINS {len(images)} IMAGE(S)]"
                    
                    documents.append({
                        "content": cleaned_text,
                        "metadata": {
                            "source": pdf_path,
                            "page": page_num + 1,
                            "total_pages": len(reader.pages),
                            "has_images": len(images) > 0 if images else False,
                            "has_tables": bool(table_text),
                            "page_type": "text" if not images and not table_text else "mixed"
                        }
                    })
                except Exception as page_error:
                    print(f"Warning: Could not process page {page_num + 1}: {page_error}")
                    continue
            
            return documents
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return []
    
    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        text = text.strip()
        return text
    
    def extract_tables_info(self, text: str) -> str:
        """Identify and preserve table structures in text."""
        lines = text.split('\n')
        table_lines = []
        in_table = False
        
        for i, line in enumerate(lines):
            has_structure = '\t' in line or '|' in line or re.search(r'\s{3,}', line)
            has_numbers = bool(re.search(r'\d+', line))
            
            if has_structure and (has_numbers or in_table):
                table_lines.append(line)
                in_table = True
            elif in_table and not line.strip():
                in_table = False
            elif in_table:
                table_lines.append(line)
        
        if table_lines:
            return '\n'.join(table_lines)
        return ""
