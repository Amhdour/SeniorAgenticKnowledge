"""
Unit tests for RAG pipeline and LLM integration.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from src.rag import GroqLLMClient, RAGPipeline
from src.vectorstore import Document, SearchResult


@patch('src.rag.requests.post')
def test_groq_client_call_chat(mock_post):
    """Test Groq API chat call."""
    mock_response = Mock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Test response"}}]
    }
    mock_response.raise_for_status = Mock()
    mock_post.return_value = mock_response
    
    client = GroqLLMClient(api_key="test_key")
    messages = [{"role": "user", "content": "Test question"}]
    
    result = client.call_chat(messages)
    
    assert "choices" in result
    assert result["choices"][0]["message"]["content"] == "Test response"
    mock_post.assert_called_once()


@patch('src.rag.requests.post')
def test_groq_client_generate_answer(mock_post):
    """Test answer generation."""
    mock_response = Mock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Generated answer"}}]
    }
    mock_response.raise_for_status = Mock()
    mock_post.return_value = mock_response
    
    client = GroqLLMClient(api_key="test_key")
    answer = client.generate_answer("Question?", "Context text")
    
    assert answer == "Generated answer"


def test_groq_client_missing_key():
    """Test error when API key is missing."""
    with patch('src.config.Config.get_groq_api_key', return_value=None):
        with pytest.raises(ValueError, match="Groq API key not provided"):
            GroqLLMClient()


@pytest.fixture
def mock_components():
    """Create mock components for RAG pipeline."""
    mock_embedding = Mock()
    mock_embedding.embed_text.return_value = np.random.rand(128).astype(np.float32)
    
    mock_vector_store = Mock()
    
    doc1 = Document(
        id="doc_1",
        content="Test document 1 content",
        metadata={"source": "test1.txt", "type": "text"}
    )
    doc2 = Document(
        id="doc_2",
        content="Test document 2 content",
        metadata={"source": "test2.txt", "type": "text"}
    )
    
    mock_vector_store.search.return_value = [
        SearchResult(document=doc1, score=0.95, rank=1),
        SearchResult(document=doc2, score=0.85, rank=2)
    ]
    
    mock_llm = Mock()
    mock_llm.generate_answer.return_value = "Generated answer based on context"
    
    return {
        'embedding': mock_embedding,
        'vector_store': mock_vector_store,
        'llm': mock_llm
    }


def test_rag_pipeline_query(mock_components):
    """Test end-to-end RAG query."""
    pipeline = RAGPipeline(
        embedding_adapter=mock_components['embedding'],
        vector_store=mock_components['vector_store'],
        llm_client=mock_components['llm']
    )
    
    result = pipeline.query("Test question?", top_k=5, min_score=0.7)
    
    assert "answer" in result
    assert "sources" in result
    assert "retrieved_count" in result
    assert result["answer"] == "Generated answer based on context"
    assert len(result["sources"]) == 2


def test_rag_pipeline_query_no_results(mock_components):
    """Test RAG query with no matching results."""
    mock_components['vector_store'].search.return_value = []
    
    pipeline = RAGPipeline(
        embedding_adapter=mock_components['embedding'],
        vector_store=mock_components['vector_store'],
        llm_client=mock_components['llm']
    )
    
    result = pipeline.query("Test question?")
    
    assert "couldn't find relevant information" in result["answer"].lower()
    assert len(result["sources"]) == 0


def test_rag_pipeline_query_filtered(mock_components):
    """Test RAG query with score filtering."""
    doc1 = Document(
        id="doc_1",
        content="High score document",
        metadata={"source": "test1.txt", "type": "text"}
    )
    doc2 = Document(
        id="doc_2",
        content="Low score document",
        metadata={"source": "test2.txt", "type": "text"}
    )
    
    mock_components['vector_store'].search.return_value = [
        SearchResult(document=doc1, score=0.95, rank=1),
        SearchResult(document=doc2, score=0.5, rank=2)
    ]
    
    pipeline = RAGPipeline(
        embedding_adapter=mock_components['embedding'],
        vector_store=mock_components['vector_store'],
        llm_client=mock_components['llm']
    )
    
    result = pipeline.query("Test question?", min_score=0.7)
    
    assert result["filtered_count"] == 1
    assert len(result["sources"]) == 1
    assert result["sources"][0]["score"] >= 0.7
