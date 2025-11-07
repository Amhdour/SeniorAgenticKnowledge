"""
Document refresh and incremental update system.
Handles timestamp-based change detection and re-indexing.
"""

import logging
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
import json

from src.ingest import DocumentIngestor, TextChunk
from src.embed import EmbeddingAdapter
from src.vectorstore import VectorStoreAdapter, Document

logger = logging.getLogger(__name__)


class DocumentRegistry:
    """Track ingested documents and their metadata."""
    
    def __init__(self, registry_file: str = "./data/document_registry.json"):
        self.registry_file = registry_file
        self.registry: Dict[str, Dict[str, Any]] = {}
        self._load_registry()
    
    def _load_registry(self) -> None:
        """Load registry from file."""
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, 'r') as f:
                    self.registry = json.load(f)
                logger.info(f"Loaded registry with {len(self.registry)} documents")
            except Exception as e:
                logger.error(f"Error loading registry: {e}")
                self.registry = {}
    
    def _save_registry(self) -> None:
        """Save registry to file."""
        try:
            os.makedirs(os.path.dirname(self.registry_file), exist_ok=True)
            with open(self.registry_file, 'w') as f:
                json.dump(self.registry, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving registry: {e}")
    
    def register_document(
        self,
        source: str,
        doc_type: str,
        chunk_count: int,
        metadata: Dict[str, Any] = None
    ) -> None:
        """Register or update a document."""
        self.registry[source] = {
            'type': doc_type,
            'chunk_count': chunk_count,
            'last_indexed': datetime.utcnow().isoformat(),
            'metadata': metadata or {}
        }
        self._save_registry()
    
    def get_document(self, source: str) -> Optional[Dict[str, Any]]:
        """Get document metadata from registry."""
        return self.registry.get(source)
    
    def get_all_sources(self) -> List[str]:
        """Get all registered document sources."""
        return list(self.registry.keys())
    
    def remove_document(self, source: str) -> None:
        """Remove a document from registry."""
        if source in self.registry:
            del self.registry[source]
            self._save_registry()


class RefreshManager:
    """Manage document refresh and incremental updates."""
    
    def __init__(
        self,
        ingestor: DocumentIngestor,
        embedding_adapter: EmbeddingAdapter,
        vector_store: VectorStoreAdapter,
        registry: DocumentRegistry = None
    ):
        self.ingestor = ingestor
        self.embedding_adapter = embedding_adapter
        self.vector_store = vector_store
        self.registry = registry or DocumentRegistry()
    
    def refresh_document(self, source: str, source_type: str = "file") -> Dict[str, Any]:
        """
        Refresh a single document with incremental update.
        
        Args:
            source: File path or URL
            source_type: 'file' or 'url'
        
        Returns:
            Update statistics
        """
        existing = self.registry.get_document(source)
        
        if existing:
            logger.info(f"Refreshing existing document: {source}")
            deleted_count = self.vector_store.delete_by_source(source)
        else:
            logger.info(f"Adding new document: {source}")
            deleted_count = 0
        
        if source_type == "file":
            chunks = self.ingestor.ingest_file(source)
        elif source_type == "url":
            chunks = self.ingestor.ingest_url(source)
        else:
            raise ValueError(f"Unknown source type: {source_type}")
        
        if not chunks:
            return {
                'source': source,
                'status': 'no_content',
                'chunks_added': 0,
                'chunks_deleted': deleted_count
            }
        
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_adapter.embed_batch(texts)
        
        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            doc = Document(
                id=chunk.id,
                content=chunk.text,
                metadata={
                    'source': source,
                    'chunk_index': chunk.chunk_index,
                    'timestamp': chunk.timestamp,
                    **chunk.metadata
                },
                embedding=embedding
            )
            documents.append(doc)
        
        self.vector_store.add_documents(documents)
        
        self.registry.register_document(
            source=source,
            doc_type=chunks[0].metadata.get('type', 'unknown'),
            chunk_count=len(chunks),
            metadata=chunks[0].metadata
        )
        
        self.vector_store.save()
        
        return {
            'source': source,
            'status': 'refreshed' if existing else 'added',
            'chunks_added': len(chunks),
            'chunks_deleted': deleted_count
        }
    
    def refresh_all(self) -> Dict[str, Any]:
        """Refresh all registered documents."""
        sources = self.registry.get_all_sources()
        
        results = {
            'total': len(sources),
            'successful': 0,
            'failed': 0,
            'details': []
        }
        
        for source in sources:
            try:
                doc_info = self.registry.get_document(source)
                source_type = 'url' if source.startswith(('http://', 'https://')) else 'file'
                
                result = self.refresh_document(source, source_type)
                results['successful'] += 1
                results['details'].append(result)
            except Exception as e:
                logger.error(f"Error refreshing {source}: {e}")
                results['failed'] += 1
                results['details'].append({
                    'source': source,
                    'status': 'error',
                    'error': str(e)
                })
        
        return results
    
    def remove_document(self, source: str) -> Dict[str, Any]:
        """Remove a document from the system."""
        deleted_count = self.vector_store.delete_by_source(source)
        self.registry.remove_document(source)
        self.vector_store.save()
        
        return {
            'source': source,
            'status': 'removed',
            'chunks_deleted': deleted_count
        }
