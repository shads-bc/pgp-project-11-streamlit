"""
app.py
------
Smart Support Copilot — Main Streamlit Application

Samsung-like consumer electronics support system that:
  1. Loads product manuals / FAQs via PDF or TXT upload (RAG)
  2. Classifies each query as Troubleshooting / Comparison / General
  3. Retrieves relevant document chunks from a FAISS vector store
  4. Routes to a type-specific prompt and calls the selected LLM
  5. Streams the structured response back to the user

Supports two LLM providers (switchable from the sidebar):
  - OpenAI  (cloud) — requires API key in key_config.json or Streamlit secrets
  - Ollama  (local) — requires Ollama running on localhost:11434

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st

from llm.openai_client import (
    get_client,
    stream_llm,
    OPENAI_MODEL,
    OLLAMA_MODEL,
    OLLAMA,           # sentinel string — passed instead of a client object for Ollama
)
from rag.document_loader import load_file, chunk_text
from rag.vector_store import build_vector_store, retrieve_docs
from classifier.query_classifier import classify_query
from prompts.prompt_templates import build_prompt
from utils.helpers import (
    format_chat_history,
    format_retrieved_docs,
    build_source_hint,
    get_query_type_label,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Smart Support Copilot",
    page_icon="",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history: [{role, content}, ...]

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None    # FAISS index

if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False    # flag: at least one doc is indexed

if "doc_names" not in st.session_state:
    st.session_state.doc_names = []         # names of loaded files for display

if "provider" not in st.session_state:
    st.session_state.provider = "OpenAI"   # active LLM provider

# ---------------------------------------------------------------------------
# Clients (cached per provider so switching re-creates as needed)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_openai_client():
    """Initialise and cache the OpenAI cloud client."""
    return get_client()


# Try to pre-load the OpenAI client (non-fatal if key is missing when using Ollama)
openai_client = None
try:
    openai_client = load_openai_client()
except ValueError:
    pass  # shown as a warning in the sidebar when OpenAI provider is selected

# Ollama needs no client object — the ollama package is called directly (as in llm_model.ipynb)


# ---------------------------------------------------------------------------
# Default document loader (galaxy.txt pre-loaded on first run)
# ---------------------------------------------------------------------------

def load_default_document(provider: str, api_key: str = None):
    """
    Pre-load the built-in Samsung Galaxy manual so the app works immediately
    without requiring the user to upload a file.
    Rebuilds the vector store with the correct embedding provider.
    """
    default_path = os.path.join(os.path.dirname(__file__), "data", "galaxy.txt")
    if not os.path.exists(default_path):
        return

    with open(default_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    st.session_state.vector_store = build_vector_store(chunks, api_key=api_key, provider=provider)
    st.session_state.docs_loaded = True
    st.session_state.doc_names = ["galaxy.txt (default)"]


# Auto-load default document on first run (using the stored provider)
if not st.session_state.docs_loaded:
    _key = openai_client.api_key if openai_client else None
    _prov = "ollama" if st.session_state.provider == "Ollama (Local)" else "openai"
    with st.spinner("Loading default Samsung Galaxy manual…"):
        load_default_document(_prov, api_key=_key)


# ---------------------------------------------------------------------------
# Sidebar — document upload and status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Smart Support Copilot")
    st.markdown("**Samsung Consumer Electronics Support**")
    st.divider()

    # --- LLM Provider toggle ---
    st.subheader("LLM Provider")
    selected_provider = st.radio(
        "Choose your LLM",
        options=["OpenAI", "Ollama (Local)"],
        index=0 if st.session_state.provider == "OpenAI" else 1,
        help=(
            "OpenAI: cloud model, needs API key.\n"
            "Ollama: local model, needs Ollama running on localhost:11434."
        ),
    )

    # Detect provider switch → rebuild vector store with correct embeddings
    if selected_provider != st.session_state.provider:
        st.session_state.provider = selected_provider
        st.session_state.vector_store = None
        st.session_state.docs_loaded = False
        st.session_state.doc_names = []
        st.rerun()

    # Show provider-specific status / instructions
    if st.session_state.provider == "Ollama (Local)":
        st.info(
            "Ollama must be running locally.\n\n"
            "**Setup (once):**\n"
            "```\nollama pull llama3.2\n"
            "ollama pull nomic-embed-text\n```"
        )
    else:
        if openai_client is None:
            st.warning("OpenAI API key not found. Add it to `key_config.json`.")

    st.divider()

    # --- Knowledge base status ---
    st.subheader("Knowledge Base")
    if st.session_state.docs_loaded:
        st.success(f"{len(st.session_state.doc_names)} document(s) loaded")
        for name in st.session_state.doc_names:
            st.caption(f"• {name}")
    else:
        st.warning("No documents loaded yet.")

    st.divider()

    # --- File upload ---
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT manuals / FAQs",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Files are chunked and embedded into a FAISS vector store for RAG retrieval.",
    )

    if st.button("Load Documents", type="primary", disabled=not uploaded_files):
        all_chunks = []
        names = []
        with st.spinner("Processing documents…"):
            for f in uploaded_files:
                text = load_file(f)
                chunks = chunk_text(text)
                all_chunks.extend(chunks)
                names.append(f.name)

        with st.spinner("Building vector store…"):
            _api_key = openai_client.api_key if openai_client else None
            _prov = "ollama" if st.session_state.provider == "Ollama (Local)" else "openai"
            st.session_state.vector_store = build_vector_store(
                all_chunks, api_key=_api_key, provider=_prov
            )
            st.session_state.docs_loaded = True
            st.session_state.doc_names = names

        st.success(f"Loaded {len(names)} document(s) with {len(all_chunks)} chunks.")
        st.rerun()

    st.divider()

    # --- Clear conversation ---
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # --- Query type legend ---
    st.subheader("Query Types")
    st.markdown("""
- **Troubleshooting**: Device problems, errors, fixes
- **Comparison**: Compare products or features
- **General**: Definitions, how-to, FAQs
""")

    st.divider()
    _model_label = OLLAMA_MODEL if st.session_state.provider == "Ollama (Local)" else OPENAI_MODEL
    st.caption(f"Provider: **{st.session_state.provider}** · Model: `{_model_label}` · RAG: FAISS")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("Smart Support Copilot")
st.markdown(
    "Ask any question about Samsung consumer electronics. "
    "The system will classify your query and retrieve answers from the loaded documents."
)

# Sample queries to guide the user
with st.expander("Sample queries to try"):
    st.markdown("""
- `Why is my Galaxy phone overheating?` *(Troubleshooting)*
- `Compare Galaxy S23 vs S24` *(Comparison)*
- `What is Knox Security?` *(General)*
- `How do I reset my Samsung Smart TV?` *(Troubleshooting)*
- `What if this keeps happening?` *(Follow-up — context aware)*
""")

st.divider()

# ---------------------------------------------------------------------------
# Display chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Chat input and response pipeline
# ---------------------------------------------------------------------------

if user_query := st.chat_input("Type your support question here…"):

    # Guard: no vector store available
    if not st.session_state.docs_loaded or st.session_state.vector_store is None:
        st.warning("Please upload a document first, or wait for the default document to load.")
        st.stop()

    # Resolve the active provider/client and model.
    # For Ollama: pass the OLLAMA sentinel string — the ollama package is called directly
    #             inside stream_llm() / call_llm(), exactly as in llm_model.ipynb.
    # For OpenAI: pass the OpenAI client object.
    if st.session_state.provider == "Ollama (Local)":
        active = OLLAMA          # sentinel — no client object needed
        active_model = OLLAMA_MODEL
    else:
        if openai_client is None:
            st.error("OpenAI API key not found. Switch to Ollama (Local) in the sidebar, or add your key.")
            st.stop()
        active = openai_client
        active_model = OPENAI_MODEL

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_query)

    # Append to history before processing (so classifier sees it as context)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # --- Step 1: Classify the query ---
    history_str = format_chat_history(st.session_state.messages[:-1])  # exclude current msg
    query_type = classify_query(active, user_query, history_str, model=active_model)

    # --- Step 2: Retrieve relevant document chunks via FAISS ---
    retrieved = retrieve_docs(st.session_state.vector_store, user_query)
    docs_str = format_retrieved_docs(retrieved)

    # --- Step 3: Build the type-specific prompt ---
    llm_messages = build_prompt(
        query_type=query_type,
        retrieved_docs=docs_str,
        chat_history=history_str,
        query=user_query,
    )

    # --- Step 4: Stream the LLM response ---
    label, colour = get_query_type_label(query_type)

    with st.chat_message("assistant"):
        # Show query type badge above the response
        st.markdown(f"**Query type detected:** :{colour}[{label}]")
        st.divider()

        # stream_llm() yields plain text chunks for both OpenAI and Ollama,
        # hiding the different response formats (chunk.choices vs chunk["message"])
        response_placeholder = st.empty()
        full_response = ""

        for delta in stream_llm(active, llm_messages, model=active_model):
            full_response += delta
            response_placeholder.markdown(full_response + "▌")  # cursor effect

        # Replace cursor with final response
        response_placeholder.markdown(full_response)

        # --- Source / confidence hint ---
        source_hint = build_source_hint(retrieved)
        st.caption(f"*{source_hint}*")

        # --- Debug expander: show retrieved chunks ---
        with st.expander("View retrieved document excerpts"):
            for i, doc in enumerate(retrieved):
                st.markdown(f"**Excerpt {i+1}:**")
                st.text(doc[:400] + ("…" if len(doc) > 400 else ""))

    # Append assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
