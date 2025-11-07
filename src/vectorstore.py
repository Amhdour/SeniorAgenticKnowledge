"""
Vector store adapters for storing and retrieving embeddings.
Supports FAISS with pluggable interface for other vector databases.
"""

import logging
import os
import pickle
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np
import faiss
from src.config import Config

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Document with metadata."""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None


@dataclass
class SearchResult:
    """Search result with score."""
    document: Document
    score: float
    rank: int


class VectorStoreAdapter(ABC):
    """Abstract base class for vector store providers."""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents with embeddings to the vector store."""
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for similar documents."""
        pass
    
    @abstractmethod
    def delete_by_source(self, source: str) -> int:
        """Delete all documents from a specific source."""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        pass
    
    @abstractmethod
    def save(self) -> None:
        """Persist vector store to disk."""
        pass
    
    @abstractmethod
    def load(self) -> None:
        """Load vector store from disk."""
        pass


class FAISSVectorStore(VectorStoreAdapter):
    """FAISS vector store implementation."""
    
    def __init__(self, dimension: int, store_path: str = None):
        self.dimension = dimension
        self.store_path = store_path or Config.VECTOR_STORE_PATH
        self.index_path = os.path.join(self.store_path, "faiss.index")
        self.metadata_path = os.path.join(self.store_path, "metadata.pkl")
        
        os.makedirs(self.store_path, exist_ok=True)
        
        self.index = faiss.IndexFlatL2(dimension)
        self.documents: List[Document] = []
        
        if os.path.exists(self.index_path):
            self.load()
        
        logger.info(f"Initialized FAISS vector store with dimension: {dimension}")
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents with embeddings to the vector store."""
        if not documents:
            return
        
        embeddings = np.array([doc.embedding for doc in documents], dtype=np.float32)
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} doesn't match "
                f"index dimension {self.dimension}"
            )
        
        self.index.add(embeddings)
        self.documents.extend(documents)
        
        logger.info(f"Added {len(documents)} documents to vector store")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for similar documents using L2 distance."""
        if self.index.ntotal == 0:
            return []
        
        top_k = min(top_k, self.index.ntotal)
        
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for rank, (idx, distance) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.documents):
                similarity_score = 1.0 / (1.0 + distance)
                
                results.append(SearchResult(
                    document=self.documents[idx],
                    score=similarity_score,
                    rank=rank + 1
                ))
        
        return results
    
    def delete_by_source(self, source: str) -> int:
        """Delete all documents from a specific source and rebuild index."""
        original_count = len(self.documents)
        
        self.documents = [
            doc for doc in self.documents 
            if doc.metadata.get('source') != source
        ]
        
        deleted_count = original_count - len(self.documents)
        
        if deleted_count > 0:
            self.index = faiss.IndexFlatL2(self.dimension)
            
            if self.documents:
                embeddings = np.array(
                    [doc.embedding for doc in self.documents], 
                    dtype=np.float32
                )
                self.index.add(embeddings)
            
            logger.info(f"Deleted {deleted_count} documents from source: {source}")
        
        return deleted_count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        sources = {}
        for doc in self.documents:
            source = doc.metadata.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
        
        return {
            "total_documents": len(self.documents),
            "index_size": self.index.ntotal,
            "dimension": self.dimension,
            "sources": sources
        }
    
    def save(self) -> None:
        """Persist vector store to disk."""
        try:
            faiss.write_index(self.index, self.index_path)
            
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.documents, f)
            
            logger.info(f"Saved vector store to {self.store_path}")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
            raise
    
    def load(self) -> None:
        """Load vector store from disk."""
        try:
            if os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
                logger.info(f"Loaded FAISS index from {self.index_path}")
            
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'rb') as f:
                    self.documents = pickle.load(f)
                logger.info(f"Loaded {len(self.documents)} documents from metadata")
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            raise


def get_vector_store(dimension: int, store_type: str = None) -> VectorStoreAdapter:
    """Factory function to get vector store adapter."""
    store_type = store_type or Config.VECTOR_STORE_TYPE
    
    if store_type == "faiss":
        return FAISSVectorStore(dimension=dimension)
    else:
        raise ValueError(f"Unknown vector store type: {store_type}")
