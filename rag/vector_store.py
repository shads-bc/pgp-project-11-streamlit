"""
rag/vector_store.py
-------------------
Builds and queries a FAISS in-memory vector store.

Supports two embedding providers:
  - "openai"  → OpenAI text-embedding model (cloud, needs API key)
  - "ollama"  → nomic-embed-text via Ollama's OpenAI-compatible /v1/embeddings endpoint

Both providers use the same OpenAIEmbeddings class — only the base_url and
model differ, so no extra Ollama library is required.

Flow:
  chunks (list of str)
    → Embeddings model converts each chunk to a dense float vector
    → FAISS indexes all vectors for fast similarity search
    → retrieve_docs() returns the top-k closest chunks to a query
"""

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from llm.openai_client import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL

# Number of document chunks to retrieve per query
TOP_K = 3


def _get_embeddings(provider: str, api_key: str):
    """
    Return the correct LangChain embeddings object for the given provider.

    OpenAI:  calls OpenAI's cloud embedding API
    Ollama:  calls Ollama's local /v1/embeddings endpoint (OpenAI-compatible)
             Requires: ollama pull nomic-embed-text
    """
    if provider == "ollama":
        return OpenAIEmbeddings(
            openai_api_key="ollama",        # placeholder — Ollama ignores this
            openai_api_base=OLLAMA_BASE_URL,
            model=OLLAMA_EMBED_MODEL,
        )
    # Default: OpenAI cloud embeddings
    return OpenAIEmbeddings(openai_api_key=api_key)


def build_vector_store(chunks: list[str], api_key: str = None, provider: str = "openai"):
    """
    Create a FAISS vector store from a list of text chunks.

    Args:
        chunks:   List of text strings from document_loader.chunk_text()
        api_key:  OpenAI API key (required when provider="openai", ignored for ollama)
        provider: "openai" or "ollama"

    Returns:
        FAISS vector store object (held in Streamlit session state by the caller).
    """
    embeddings = _get_embeddings(provider, api_key)
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store


def retrieve_docs(vector_store, query: str, k: int = TOP_K) -> list[str]:
    """
    Perform a semantic similarity search against the FAISS index.

    Args:
        vector_store: FAISS object returned by build_vector_store()
        query:        The user's question (raw text)
        k:            Number of top chunks to return

    Returns:
        List of raw text strings from the most relevant chunks.
    """
    results = vector_store.similarity_search(query, k=k)
    return [doc.page_content for doc in results]
