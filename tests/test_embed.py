"""
Unit tests for embedding adapters.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.embed import OpenAIEmbeddingAdapter, get_embedding_adapter


@patch('src.embed.OpenAI')
def test_openai_adapter_initialization(mock_openai_class):
    """Test OpenAI adapter initialization."""
    mock_client = Mock()
    mock_openai_class.return_value = mock_client
    
    adapter = OpenAIEmbeddingAdapter(api_key="test_key")
    
    assert adapter.api_key == "test_key"
    assert adapter.model == "text-embedding-3-small" or "ada" in adapter.model
    mock_openai_class.assert_called_once()


@patch('src.embed.OpenAI')
def test_openai_adapter_embed_text(mock_openai_class):
    """Test single text embedding."""
    mock_client = Mock()
    mock_response = Mock()
    mock_response.data = [Mock(embedding=[0.1] * 1536)]
    mock_client.embeddings.create.return_value = mock_response
    mock_openai_class.return_value = mock_client
    
    adapter = OpenAIEmbeddingAdapter(api_key="test_key")
    embedding = adapter.embed_text("Test text")
    
    assert isinstance(embedding, np.ndarray)
    assert len(embedding) == 1536
    assert embedding.dtype == np.float32


@patch('src.embed.OpenAI')
def test_openai_adapter_embed_batch(mock_openai_class):
    """Test batch text embedding."""
    mock_client = Mock()
    mock_response = Mock()
    mock_response.data = [
        Mock(embedding=[0.1] * 1536),
        Mock(embedding=[0.2] * 1536)
    ]
    mock_client.embeddings.create.return_value = mock_response
    mock_openai_class.return_value = mock_client
    
    adapter = OpenAIEmbeddingAdapter(api_key="test_key")
    embeddings = adapter.embed_batch(["Text 1", "Text 2"])
    
    assert len(embeddings) == 2
    assert all(isinstance(e, np.ndarray) for e in embeddings)
    assert all(len(e) == 1536 for e in embeddings)


def test_openai_adapter_missing_key():
    """Test error when API key is missing."""
    with patch('src.config.Config.get_openai_api_key', return_value=None):
        with pytest.raises(ValueError, match="OpenAI API key not provided"):
            OpenAIEmbeddingAdapter()


def test_get_embedding_adapter_openai():
    """Test factory function for OpenAI adapter."""
    with patch('src.embed.OpenAIEmbeddingAdapter') as mock_adapter:
        get_embedding_adapter("openai")
        mock_adapter.assert_called_once()


def test_get_embedding_adapter_unsupported():
    """Test factory function with unsupported provider."""
    with pytest.raises(ValueError, match="Unknown embedding provider"):
        get_embedding_adapter("unsupported_provider")
