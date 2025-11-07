"""
Document ingestion connectors and text chunking.
Supports PDF, web pages, Markdown, and CSV files.
"""

import logging
import hashlib
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass
import os

import pypdf
import trafilatura
import pandas as pd
from bs4 import BeautifulSoup
import tiktoken

from src.config import Config

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Text chunk with metadata."""
    id: str
    text: str
    source: str
    chunk_index: int
    timestamp: str
    metadata: Dict[str, Any]


class TextChunker:
    """Split text into chunks based on token count."""
    
    def __init__(self, chunk_size: int = None, overlap: int = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.overlap = overlap or Config.CHUNK_OVERLAP
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def chunk_text(self, text: str, source: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """Split text into overlapping chunks."""
        if not text or not text.strip():
            return []
        
        metadata = metadata or {}
        tokens = self.encoding.encode(text)
        chunks = []
        
        start_idx = 0
        chunk_index = 0
        
        while start_idx < len(tokens):
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.encoding.decode(chunk_tokens)
            
            chunk_id = hashlib.md5(
                f"{source}_{chunk_index}_{chunk_text[:100]}".encode()
            ).hexdigest()
            
            chunks.append(TextChunk(
                id=chunk_id,
                text=chunk_text.strip(),
                source=source,
                chunk_index=chunk_index,
                timestamp=datetime.utcnow().isoformat(),
                metadata=metadata
            ))
            
            chunk_index += 1
            start_idx = end_idx - self.overlap
            
            if end_idx >= len(tokens):
                break
        
        logger.info(f"Created {len(chunks)} chunks from {source}")
        return chunks


class PDFConnector:
    """Extract text from PDF files."""
    
    def __init__(self):
        self.chunker = TextChunker()
    
    def ingest(self, file_path: str) -> List[TextChunk]:
        """Extract and chunk text from PDF."""
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = pypdf.PdfReader(f)
                text_parts = []
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
                
                full_text = "\n\n".join(text_parts)
                
                metadata = {
                    "type": "pdf",
                    "filename": os.path.basename(file_path),
                    "pages": len(pdf_reader.pages)
                }
                
                return self.chunker.chunk_text(full_text, file_path, metadata)
        except Exception as e:
            logger.error(f"Error ingesting PDF {file_path}: {e}")
            raise


class WebConnector:
    """Extract text from web pages using trafilatura."""
    
    def __init__(self):
        self.chunker = TextChunker()
    
    def ingest(self, url: str) -> List[TextChunk]:
        """Extract and chunk text from web page."""
        try:
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                raise ValueError(f"Could not fetch URL: {url}")
            
            text = trafilatura.extract(downloaded)
            if not text:
                raise ValueError(f"Could not extract text from URL: {url}")
            
            metadata = {
                "type": "web",
                "url": url
            }
            
            return self.chunker.chunk_text(text, url, metadata)
        except Exception as e:
            logger.error(f"Error ingesting web page {url}: {e}")
            raise


class MarkdownConnector:
    """Extract text from Markdown files."""
    
    def __init__(self):
        self.chunker = TextChunker()
    
    def ingest(self, file_path: str) -> List[TextChunk]:
        """Extract and chunk text from Markdown."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            metadata = {
                "type": "markdown",
                "filename": os.path.basename(file_path)
            }
            
            return self.chunker.chunk_text(text, file_path, metadata)
        except Exception as e:
            logger.error(f"Error ingesting Markdown {file_path}: {e}")
            raise


class CSVConnector:
    """Extract text from CSV files."""
    
    def __init__(self):
        self.chunker = TextChunker()
    
    def ingest(self, file_path: str, text_columns: List[str] = None) -> List[TextChunk]:
        """Extract and chunk text from CSV."""
        try:
            df = pd.read_csv(file_path)
            
            if text_columns:
                text_cols = [col for col in text_columns if col in df.columns]
            else:
                text_cols = df.select_dtypes(include=['object']).columns.tolist()
            
            if not text_cols:
                raise ValueError(f"No text columns found in CSV: {file_path}")
            
            text_parts = []
            for idx, row in df.iterrows():
                row_text = " | ".join(
                    f"{col}: {row[col]}" for col in text_cols if pd.notna(row[col])
                )
                if row_text:
                    text_parts.append(row_text)
            
            full_text = "\n".join(text_parts)
            
            metadata = {
                "type": "csv",
                "filename": os.path.basename(file_path),
                "rows": len(df),
                "columns": text_cols
            }
            
            return self.chunker.chunk_text(full_text, file_path, metadata)
        except Exception as e:
            logger.error(f"Error ingesting CSV {file_path}: {e}")
            raise


class DocumentIngestor:
    """Main document ingestion interface."""
    
    def __init__(self):
        self.pdf_connector = PDFConnector()
        self.web_connector = WebConnector()
        self.markdown_connector = MarkdownConnector()
        self.csv_connector = CSVConnector()
    
    def ingest_file(self, file_path: str, file_type: str = None) -> List[TextChunk]:
        """Ingest a file based on its type."""
        if not file_type:
            _, ext = os.path.splitext(file_path)
            file_type = ext.lower().strip('.')
        
        if file_type == 'pdf':
            return self.pdf_connector.ingest(file_path)
        elif file_type in ['md', 'markdown']:
            return self.markdown_connector.ingest(file_path)
        elif file_type == 'csv':
            return self.csv_connector.ingest(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def ingest_url(self, url: str) -> List[TextChunk]:
        """Ingest a web page."""
        return self.web_connector.ingest(url)
