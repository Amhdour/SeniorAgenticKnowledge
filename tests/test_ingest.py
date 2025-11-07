"""
Unit tests for document ingestion and text chunking.
"""

import pytest
import os
from src.ingest import TextChunker, PDFConnector, MarkdownConnector, CSVConnector, DocumentIngestor


def test_text_chunker_basic():
    """Test basic text chunking functionality."""
    chunker = TextChunker(chunk_size=100, overlap=20)
    
    text = "This is a test document. " * 50
    chunks = chunker.chunk_text(text, source="test.txt")
    
    assert len(chunks) > 0
    assert all(chunk.source == "test.txt" for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
    assert all(hasattr(chunk, 'id') for chunk in chunks)


def test_text_chunker_empty_text():
    """Test chunking with empty text."""
    chunker = TextChunker()
    
    chunks = chunker.chunk_text("", source="empty.txt")
    assert len(chunks) == 0
    
    chunks = chunker.chunk_text("   ", source="whitespace.txt")
    assert len(chunks) == 0


def test_text_chunker_metadata():
    """Test that metadata is preserved in chunks."""
    chunker = TextChunker()
    
    text = "Test text with metadata."
    metadata = {"author": "Test Author", "year": 2024}
    
    chunks = chunker.chunk_text(text, source="test.txt", metadata=metadata)
    
    assert len(chunks) > 0
    assert chunks[0].metadata["author"] == "Test Author"
    assert chunks[0].metadata["year"] == 2024


def test_markdown_connector(tmp_path):
    """Test Markdown file ingestion."""
    connector = MarkdownConnector()
    
    md_file = tmp_path / "test.md"
    md_file.write_text("# Test Markdown\n\nThis is a test markdown file.")
    
    chunks = connector.ingest(str(md_file))
    
    assert len(chunks) > 0
    assert chunks[0].metadata["type"] == "markdown"
    assert chunks[0].metadata["filename"] == "test.md"


def test_csv_connector(tmp_path):
    """Test CSV file ingestion."""
    connector = CSVConnector()
    
    csv_file = tmp_path / "test.csv"
    csv_file.write_text("name,description\nItem1,Description 1\nItem2,Description 2")
    
    chunks = connector.ingest(str(csv_file))
    
    assert len(chunks) > 0
    assert chunks[0].metadata["type"] == "csv"
    assert "name" in chunks[0].metadata["columns"] or "description" in chunks[0].metadata["columns"]


def test_document_ingestor_auto_detect(tmp_path):
    """Test document type auto-detection."""
    ingestor = DocumentIngestor()
    
    md_file = tmp_path / "test.md"
    md_file.write_text("# Test\nContent")
    
    chunks = ingestor.ingest_file(str(md_file))
    
    assert len(chunks) > 0
    assert chunks[0].metadata["type"] == "markdown"


def test_document_ingestor_unsupported_type():
    """Test handling of unsupported file types."""
    ingestor = DocumentIngestor()
    
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingestor.ingest_file("test.xyz")
