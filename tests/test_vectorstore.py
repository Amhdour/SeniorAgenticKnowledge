"""
Unit tests for vector store adapters.
"""

import pytest
import numpy as np
import tempfile
import shutil
from src.vectorstore import FAISSVectorStore, Document, get_vector_store


@pytest.fixture
def temp_store_path():
    """Create temporary directory for vector store."""
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def sample_documents():
    """Create sample documents for testing."""
    docs = []
    for i in range(5):
        doc = Document(
            id=f"doc_{i}",
            content=f"This is test document {i}",
            metadata={"source": f"test_{i}.txt", "index": i},
            embedding=np.random.rand(128).astype(np.float32)
        )
        docs.append(doc)
    return docs


def test_faiss_store_initialization(temp_store_path):
    """Test FAISS store initialization."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    
    assert store.dimension == 128
    assert store.index.ntotal == 0
    assert len(store.documents) == 0


def test_faiss_store_add_documents(temp_store_path, sample_documents):
    """Test adding documents to FAISS store."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    store.add_documents(sample_documents)
    
    assert store.index.ntotal == 5
    assert len(store.documents) == 5


def test_faiss_store_search(temp_store_path, sample_documents):
    """Test searching in FAISS store."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    store.add_documents(sample_documents)
    
    query_embedding = np.random.rand(128).astype(np.float32)
    results = store.search(query_embedding, top_k=3)
    
    assert len(results) == 3
    assert all(hasattr(r, 'document') for r in results)
    assert all(hasattr(r, 'score') for r in results)
    assert all(hasattr(r, 'rank') for r in results)


def test_faiss_store_search_empty(temp_store_path):
    """Test searching in empty store."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    
    query_embedding = np.random.rand(128).astype(np.float32)
    results = store.search(query_embedding, top_k=3)
    
    assert len(results) == 0


def test_faiss_store_delete_by_source(temp_store_path, sample_documents):
    """Test deleting documents by source."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    store.add_documents(sample_documents)
    
    deleted = store.delete_by_source("test_0.txt")
    
    assert deleted == 1
    assert store.index.ntotal == 4
    assert len(store.documents) == 4


def test_faiss_store_stats(temp_store_path, sample_documents):
    """Test getting vector store statistics."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    store.add_documents(sample_documents)
    
    stats = store.get_stats()
    
    assert stats['total_documents'] == 5
    assert stats['index_size'] == 5
    assert stats['dimension'] == 128
    assert 'sources' in stats


def test_faiss_store_save_load(temp_store_path, sample_documents):
    """Test saving and loading vector store."""
    store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    store.add_documents(sample_documents)
    store.save()
    
    new_store = FAISSVectorStore(dimension=128, store_path=temp_store_path)
    
    assert new_store.index.ntotal == 5
    assert len(new_store.documents) == 5


def test_get_vector_store():
    """Test factory function for vector store."""
    store = get_vector_store(dimension=128, store_type="faiss")
    
    assert isinstance(store, FAISSVectorStore)


def test_get_vector_store_unsupported():
    """Test factory function with unsupported store type."""
    with pytest.raises(ValueError, match="Unknown vector store type"):
        get_vector_store(dimension=128, store_type="unsupported")
