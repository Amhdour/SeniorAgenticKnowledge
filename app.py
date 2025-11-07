"""
Streamlit UI for RAG System.
Provides tabs for document ingestion, query interface, and operations dashboard.
"""

import streamlit as st
import logging
import sys
from datetime import datetime
import os

from src.config import Config
from src.embed import get_embedding_adapter
from src.vectorstore import get_vector_store, Document
from src.ingest import DocumentIngestor
from src.rag import RAGPipeline, GroqLLMClient
from src.ops import MetricsTracker, PerformanceTimer
from src.refresh import RefreshManager, DocumentRegistry

logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def initialize_system():
    """Initialize RAG system components."""
    try:
        embedding_adapter = get_embedding_adapter()
        dimension = embedding_adapter.get_dimension()
        
        vector_store = get_vector_store(dimension=dimension)
        
        ingestor = DocumentIngestor()
        
        llm_client = GroqLLMClient()
        
        rag_pipeline = RAGPipeline(
            embedding_adapter=embedding_adapter,
            vector_store=vector_store,
            llm_client=llm_client
        )
        
        metrics_tracker = MetricsTracker()
        
        registry = DocumentRegistry()
        refresh_manager = RefreshManager(
            ingestor=ingestor,
            embedding_adapter=embedding_adapter,
            vector_store=vector_store,
            registry=registry
        )
        
        active_provider = type(embedding_adapter).__name__
        
        return {
            'embedding_adapter': embedding_adapter,
            'vector_store': vector_store,
            'ingestor': ingestor,
            'rag_pipeline': rag_pipeline,
            'metrics_tracker': metrics_tracker,
            'refresh_manager': refresh_manager,
            'active_embedding_provider': active_provider,
            'embedding_dimension': dimension
        }
    except Exception as e:
        st.error(f"Error initializing system: {e}")
        logger.error(f"Initialization error: {e}", exc_info=True)
        return None


def render_sidebar(system=None):
    """Render sidebar with configuration."""
    st.sidebar.title("⚙️ Configuration")
    
    st.sidebar.subheader("API Keys")
    groq_key = Config.get_groq_api_key()
    openai_key = Config.get_openai_api_key()
    
    if groq_key:
        st.sidebar.success("✅ Groq API Key configured")
    else:
        st.sidebar.warning("⚠️ Groq API Key not found")
    
    if openai_key:
        st.sidebar.success("✅ OpenAI API Key configured")
    else:
        st.sidebar.info("ℹ️ OpenAI API Key not configured")
    
    st.sidebar.subheader("Active Configuration")
    
    if system:
        active_provider = system.get('active_embedding_provider', 'Unknown')
        if 'SentenceTransformer' in active_provider:
            st.sidebar.success(f"🔢 Embeddings: Local (sentence-transformers)")
            st.sidebar.caption(f"Dimension: {system.get('embedding_dimension', 'N/A')}")
        elif 'OpenAI' in active_provider:
            st.sidebar.info(f"🔢 Embeddings: OpenAI (fallback)")
            st.sidebar.caption(f"Dimension: {system.get('embedding_dimension', 'N/A')}")
        else:
            st.sidebar.text(f"Embeddings: {active_provider}")
    else:
        st.sidebar.text(f"Embedding Provider: {Config.EMBEDDING_PROVIDER}")
        st.sidebar.text(f"Model: {Config.EMBEDDING_MODEL}")
    
    st.sidebar.text(f"Vector Store: {Config.VECTOR_STORE_TYPE}")
    st.sidebar.text(f"LLM: {Config.GROQ_MODEL}")
    st.sidebar.text(f"Chunk Size: {Config.CHUNK_SIZE}")
    st.sidebar.text(f"Chunk Overlap: {Config.CHUNK_OVERLAP}")


def render_ingest_tab(system):
    """Render document ingestion tab."""
    st.header("📥 Document Ingestion")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Upload Documents")
        
        upload_method = st.radio(
            "Select ingestion method:",
            ["File Upload", "Web URL"],
            horizontal=True
        )
        
        if upload_method == "File Upload":
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=["pdf", "csv", "md", "markdown"],
                help="Supported formats: PDF, CSV, Markdown"
            )
            
            if uploaded_file and st.button("Ingest File", type="primary"):
                with st.spinner("Processing document..."):
                    try:
                        temp_path = f"./data/temp/{uploaded_file.name}"
                        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
                        
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        with PerformanceTimer("File ingestion") as timer:
                            result = system['refresh_manager'].refresh_document(
                                temp_path, source_type="file"
                            )
                        
                        system['metrics_tracker'].record_ingestion(
                            timer.elapsed,
                            result['chunks_added']
                        )
                        
                        st.success(f"✅ Successfully ingested {result['chunks_added']} chunks from {uploaded_file.name}")
                        st.json(result)
                        
                    except Exception as e:
                        st.error(f"Error ingesting file: {e}")
                        system['metrics_tracker'].record_error()
                        logger.error(f"Ingestion error: {e}", exc_info=True)
        
        else:
            url = st.text_input("Enter webpage URL", placeholder="https://example.com/article")
            
            if url and st.button("Ingest URL", type="primary"):
                with st.spinner("Fetching and processing webpage..."):
                    try:
                        with PerformanceTimer("URL ingestion") as timer:
                            result = system['refresh_manager'].refresh_document(
                                url, source_type="url"
                            )
                        
                        system['metrics_tracker'].record_ingestion(
                            timer.elapsed,
                            result['chunks_added']
                        )
                        
                        st.success(f"✅ Successfully ingested {result['chunks_added']} chunks from URL")
                        st.json(result)
                        
                    except Exception as e:
                        st.error(f"Error ingesting URL: {e}")
                        system['metrics_tracker'].record_error()
                        logger.error(f"URL ingestion error: {e}", exc_info=True)
    
    with col2:
        st.subheader("Recent Ingestions")
        
        sources = system['refresh_manager'].registry.get_all_sources()
        
        if sources:
            st.metric("Total Documents", len(sources))
            
            st.write("**Registered Documents:**")
            for source in sources[-10:]:
                doc_info = system['refresh_manager'].registry.get_document(source)
                with st.expander(f"📄 {os.path.basename(source)}"):
                    st.text(f"Type: {doc_info.get('type', 'unknown')}")
                    st.text(f"Chunks: {doc_info.get('chunk_count', 0)}")
                    st.text(f"Indexed: {doc_info.get('last_indexed', 'N/A')}")
                    
                    if st.button(f"Remove", key=f"remove_{source}"):
                        try:
                            result = system['refresh_manager'].remove_document(source)
                            st.success(f"Removed {result['chunks_deleted']} chunks")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error removing document: {e}")
        else:
            st.info("No documents ingested yet")


def render_query_tab(system):
    """Render query interface tab."""
    st.header("🔍 Query & Search")
    
    question = st.text_input(
        "Ask a question:",
        placeholder="What would you like to know?",
        help="Enter your question based on the ingested documents"
    )
    
    col1, col2 = st.columns([1, 1])
    with col1:
        top_k = st.slider("Number of results", 1, 10, Config.TOP_K_RESULTS)
    with col2:
        min_score = st.slider("Minimum similarity score", 0.0, 1.0, Config.MIN_SIMILARITY_SCORE, 0.05)
    
    if st.button("Search", type="primary") and question:
        with st.spinner("Searching and generating answer..."):
            try:
                with PerformanceTimer("Query") as timer:
                    result = system['rag_pipeline'].query(
                        question=question,
                        top_k=top_k,
                        min_score=min_score
                    )
                
                system['metrics_tracker'].record_query(timer.elapsed)
                
                st.subheader("Answer")
                st.markdown(result['answer'])
                
                st.subheader("📚 Sources")
                st.caption(f"Retrieved {result['retrieved_count']} documents, {result['filtered_count']} passed threshold")
                
                if result['sources']:
                    for idx, source in enumerate(result['sources'], 1):
                        with st.expander(f"Source {idx}: {os.path.basename(source['source'])} (Score: {source['score']:.3f})"):
                            st.text(f"Type: {source['type']}")
                            st.text(f"Rank: {source['rank']}")
                            st.text(f"Chunk ID: {source['chunk_id']}")
                            st.markdown("**Preview:**")
                            st.text(source['preview'])
                else:
                    st.info("No sources found above the similarity threshold")
                
                with st.expander("View Query Details"):
                    st.json({
                        "question": result['question'],
                        "latency_seconds": round(timer.elapsed, 3),
                        "retrieved_count": result['retrieved_count'],
                        "filtered_count": result['filtered_count'],
                        "top_k": top_k,
                        "min_score": min_score
                    })
                
            except Exception as e:
                st.error(f"Error processing query: {e}")
                system['metrics_tracker'].record_error()
                logger.error(f"Query error: {e}", exc_info=True)


def render_ops_tab(system):
    """Render operations dashboard tab."""
    st.header("📊 Operations Dashboard")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("System Metrics")
        
        metrics = system['metrics_tracker'].get_metrics()
        
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Total Queries", metrics['query_count'])
        with metric_cols[1]:
            st.metric("Total Ingestions", metrics['ingestion_count'])
        with metric_cols[2]:
            st.metric("Documents", metrics['total_documents'])
        with metric_cols[3]:
            st.metric("Errors", metrics['error_count'])
        
        st.divider()
        
        perf_cols = st.columns(2)
        with perf_cols[0]:
            st.metric(
                "Avg Query Latency",
                f"{metrics['avg_query_latency']:.3f}s"
            )
        with perf_cols[1]:
            st.metric(
                "Avg Ingestion Latency",
                f"{metrics['avg_ingestion_latency']:.3f}s"
            )
        
        st.divider()
        
        time_cols = st.columns(2)
        with time_cols[0]:
            st.text(f"Last Query: {metrics['last_query_time'] or 'Never'}")
        with time_cols[1]:
            st.text(f"Last Ingestion: {metrics['last_ingestion_time'] or 'Never'}")
        
        st.divider()
        
        st.subheader("Vector Store Statistics")
        vs_stats = system['vector_store'].get_stats()
        
        st.json(vs_stats)
    
    with col2:
        st.subheader("Operations")
        
        if st.button("🔄 Refresh All Documents", use_container_width=True):
            with st.spinner("Refreshing all documents..."):
                try:
                    result = system['refresh_manager'].refresh_all()
                    st.success(f"✅ Refreshed {result['successful']} documents")
                    st.json(result)
                except Exception as e:
                    st.error(f"Error refreshing documents: {e}")
        
        st.divider()
        
        if st.button("💾 Save Vector Store", use_container_width=True):
            try:
                system['vector_store'].save()
                st.success("✅ Vector store saved successfully")
            except Exception as e:
                st.error(f"Error saving vector store: {e}")
        
        st.divider()
        
        st.subheader("Health Check")
        health = system['metrics_tracker'].get_health_check()
        
        if health['status'] == 'healthy':
            st.success("✅ System Healthy")
        else:
            st.error("❌ System Issues Detected")
        
        st.text(f"Timestamp: {health['timestamp']}")


def main():
    """Main application entry point."""
    st.title("🤖 RAG System - Retrieval-Augmented Generation")
    
    if not Config.validate():
        render_sidebar()
        st.error("⚠️ Missing API keys. Please configure GROQ_API_KEY and OPENAI_API_KEY in your environment.")
        st.info("💡 Add your API keys to Replit Secrets to get started. For offline operation, install sentence-transformers manually.")
        return
    
    system = initialize_system()
    
    if not system:
        render_sidebar()
        st.error("Failed to initialize system. Check logs for details.")
        return
    
    render_sidebar(system)
    
    tabs = st.tabs(["📥 Ingest", "🔍 Query", "📊 Operations"])
    
    with tabs[0]:
        render_ingest_tab(system)
    
    with tabs[1]:
        render_query_tab(system)
    
    with tabs[2]:
        render_ops_tab(system)


if __name__ == "__main__":
    main()
