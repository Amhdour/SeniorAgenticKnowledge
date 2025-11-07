"""
Embedding adapters for converting text to vectors.
Supports OpenAI embeddings with pluggable interface for other providers.
"""

import logging
from abc import ABC, abstractmethod
from typing import List
import numpy as np
from openai import OpenAI
from src.config import Config

logger = logging.getLogger(__name__)


class EmbeddingAdapter(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a batch of texts."""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        pass


class OpenAIEmbeddingAdapter(EmbeddingAdapter):
    """OpenAI embedding adapter."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or Config.get_openai_api_key()
        self.model = model or Config.OPENAI_EMBEDDING_MODEL
        
        if not self.api_key:
            raise ValueError("OpenAI API key not provided")
        
        self.client = OpenAI(api_key=self.api_key)
        self._dimension = 1536 if "ada" in self.model or "3-small" in self.model else 3072
        logger.info(f"Initialized OpenAI embedding adapter with model: {self.model}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding
        except Exception as e:
            logger.error(f"Error embedding text: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a batch of texts."""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            embeddings = [
                np.array(item.embedding, dtype=np.float32)
                for item in response.data
            ]
            return embeddings
        except Exception as e:
            logger.error(f"Error embedding batch: {e}")
            raise
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self._dimension


class SentenceTransformerAdapter(EmbeddingAdapter):
    """
    Sentence Transformers embedding adapter with lazy loading.
    Falls back to OpenAI if sentence-transformers is not available.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self._dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Initialized SentenceTransformer adapter with model: {model_name}")
        except ImportError:
            logger.error(
                "sentence-transformers not available. "
                "Install with: packager_tool add sentence-transformers"
            )
            raise ImportError(
                "sentence-transformers package not installed. "
                "Please install it or use OpenAI embeddings instead."
            )
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer model: {e}")
            raise
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.astype(np.float32)
        except Exception as e:
            logger.error(f"Error embedding text: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a batch of texts."""
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return [emb.astype(np.float32) for emb in embeddings]
        except Exception as e:
            logger.error(f"Error embedding batch: {e}")
            raise
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self._dimension


def get_embedding_adapter(provider: str = None) -> EmbeddingAdapter:
    """
    Factory function to get embedding adapter with automatic fallback.
    
    Tries sentence-transformers first (default), falls back to OpenAI if unavailable.
    """
    provider = provider or Config.EMBEDDING_PROVIDER
    
    if provider == "sentence-transformers":
        try:
            return SentenceTransformerAdapter()
        except ImportError:
            logger.warning(
                "sentence-transformers not available, falling back to OpenAI embeddings. "
                "For offline operation, install sentence-transformers manually."
            )
            if Config.get_openai_api_key():
                logger.info("Using OpenAI embeddings as fallback")
                return OpenAIEmbeddingAdapter()
            else:
                raise ValueError(
                    "sentence-transformers not available and no OpenAI API key found. "
                    "Please install sentence-transformers or provide OPENAI_API_KEY."
                )
    elif provider == "openai":
        return OpenAIEmbeddingAdapter()
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
