"""
RAG (Retrieval-Augmented Generation) pipeline.
Combines retrieval with GroqCloud LLM for question answering.
"""

import logging
import os
import requests
from typing import List, Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential
import numpy as np

from src.config import Config
from src.vectorstore import VectorStoreAdapter, SearchResult
from src.embed import EmbeddingAdapter

logger = logging.getLogger(__name__)


class GroqLLMClient:
    """GroqCloud LLM client with retry logic."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or Config.get_groq_api_key()
        self.base_url = Config.GROQ_BASE_URL
        self.model = model or Config.GROQ_MODEL
        
        if not self.api_key:
            raise ValueError("Groq API key not provided")
        
        logger.info(f"Initialized Groq LLM client with model: {self.model}")
    
    @retry(
        stop=stop_after_attempt(Config.RETRY_MAX_ATTEMPTS),
        wait=wait_exponential(
            min=Config.RETRY_MIN_WAIT,
            max=Config.RETRY_MAX_WAIT
        )
    )
    def call_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None
    ) -> Dict[str, Any]:
        """
        Call GroqCloud chat completion endpoint with retry logic.
        
        Uses OpenAI-compatible API format per Groq documentation.
        """
        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or Config.LLM_MAX_TOKENS,
            "temperature": temperature if temperature is not None else Config.LLM_TEMPERATURE,
        }
        
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error calling Groq API: {e}")
            raise
    
    def generate_answer(
        self,
        question: str,
        context: str,
        system_prompt: str = None
    ) -> str:
        """Generate an answer using retrieved context."""
        if not system_prompt:
            system_prompt = (
                "You are a helpful AI assistant. Answer the user's question "
                "based on the provided context. If the context doesn't contain "
                "enough information to answer the question, say so. "
                "Always cite the sources when possible."
            )
        
        user_message = f"""Context:
{context}

Question: {question}

Answer the question based on the context provided above."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        response = self.call_chat(messages)
        
        if response and "choices" in response and len(response["choices"]) > 0:
            return response["choices"][0]["message"]["content"]
        else:
            raise ValueError("Invalid response from Groq API")


class RAGPipeline:
    """End-to-end RAG pipeline."""
    
    def __init__(
        self,
        embedding_adapter: EmbeddingAdapter,
        vector_store: VectorStoreAdapter,
        llm_client: GroqLLMClient = None
    ):
        self.embedding_adapter = embedding_adapter
        self.vector_store = vector_store
        self.llm_client = llm_client or GroqLLMClient()
    
    def _format_context(
        self,
        search_results: List[SearchResult],
        max_tokens: int = None
    ) -> str:
        """Format search results into context string with source metadata."""
        max_tokens = max_tokens or Config.MAX_CONTEXT_TOKENS
        context_parts = []
        
        for result in search_results:
            source = result.document.metadata.get('source', 'Unknown')
            doc_type = result.document.metadata.get('type', 'document')
            
            source_info = f"[Source: {source} (Type: {doc_type}, Score: {result.score:.3f})]"
            chunk_text = result.document.content
            
            context_parts.append(f"{source_info}\n{chunk_text}\n")
        
        context = "\n---\n".join(context_parts)
        
        return context
    
    def query(
        self,
        question: str,
        top_k: int = None,
        min_score: float = None
    ) -> Dict[str, Any]:
        """
        Execute RAG query: retrieve relevant documents and generate answer.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            min_score: Minimum similarity score threshold
        
        Returns:
            Dictionary with answer, sources, and metadata
        """
        top_k = top_k or Config.TOP_K_RESULTS
        min_score = min_score or Config.MIN_SIMILARITY_SCORE
        
        query_embedding = self.embedding_adapter.embed_text(question)
        
        search_results = self.vector_store.search(query_embedding, top_k=top_k)
        
        filtered_results = [
            result for result in search_results
            if result.score >= min_score
        ]
        
        if not filtered_results:
            return {
                "answer": "I couldn't find relevant information to answer your question.",
                "sources": [],
                "retrieved_count": 0,
                "filtered_count": 0
            }
        
        context = self._format_context(filtered_results)
        
        answer = self.llm_client.generate_answer(question, context)
        
        sources = [
            {
                "source": result.document.metadata.get('source', 'Unknown'),
                "type": result.document.metadata.get('type', 'document'),
                "score": result.score,
                "rank": result.rank,
                "chunk_id": result.document.id,
                "preview": result.document.content[:200] + "..."
            }
            for result in filtered_results
        ]
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(search_results),
            "filtered_count": len(filtered_results),
            "question": question
        }
