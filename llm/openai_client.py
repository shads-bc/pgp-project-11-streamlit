"""
llm/openai_client.py
--------------------
LLM calls for two providers, matching usage patterns from llm_model.ipynb:

  OpenAI  → openai.OpenAI client  + client.chat.completions.create()
  Ollama  → ollama Python package  + ollama.chat()  (exactly as in the notebook)

The sentinel string "ollama" is used as the provider identifier throughout
the app — no Ollama "client object" is needed since the package is called directly.

Streaming differences are hidden behind stream_llm(), a generator that
yields plain text chunks for both providers so app.py stays provider-agnostic.
"""

import os
import json
import ollama as _ollama          # same package used in llm_model.ipynb
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPENAI_MODEL = "gpt-4o-mini"

OLLAMA_MODEL = "llama3.2"           # ollama pull llama3.2
OLLAMA_EMBED_MODEL = "nomic-embed-text"  # ollama pull nomic-embed-text
OLLAMA_BASE_URL = "http://localhost:11434/v1"  # used by vector_store.py for embeddings

# Sentinel — pass this instead of a client object to select the Ollama path
OLLAMA = "ollama"


# ---------------------------------------------------------------------------
# OpenAI client helpers
# ---------------------------------------------------------------------------

def get_api_key() -> str:
    """
    Load the OpenAI API key.
    Priority: st.secrets (Streamlit Cloud) → key_config.json (local) → env var.
    """
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass

    config_path = os.path.join(os.path.dirname(__file__), "..", "key_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        return config["openai"]["api_key"]

    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key

    raise ValueError(
        "OpenAI API key not found. Add it to Streamlit secrets, key_config.json, "
        "or the OPENAI_API_KEY environment variable."
    )


def get_client() -> OpenAI:
    """Return an initialised OpenAI cloud client (loads key from key_config.json)."""
    return OpenAI(api_key=get_api_key())


# ---------------------------------------------------------------------------
# Unified streaming generator — hides provider-specific chunk formats
# ---------------------------------------------------------------------------

def stream_llm(provider_or_client, messages: list[dict], model: str = None):
    """
    Generator that yields plain text chunks for real-time streaming display.
    Works identically for both providers — app.py just iterates the result.

    Args:
        provider_or_client: Either the string OLLAMA ("ollama") or an OpenAI client object.
        messages:           List of {role, content} dicts (same format for both).
        model:              Model name override; defaults to provider's default model.

    Yields:
        str — one text chunk at a time.

    Usage (app.py):
        for delta in stream_llm(active, llm_messages, active_model):
            full_response += delta
    """
    if provider_or_client == OLLAMA:
        # --- Ollama path (matches llm_model.ipynb pattern) ---
        active_model = model or OLLAMA_MODEL
        for chunk in _ollama.chat(
            model=active_model,
            messages=messages,
            stream=True,
            options={"temperature": 0.3},
            keep_alive="30m",       # keeps model loaded between queries (from notebook)
        ):
            yield chunk["message"]["content"]

    else:
        # --- OpenAI path ---
        active_model = model or OPENAI_MODEL
        for chunk in provider_or_client.chat.completions.create(
            model=active_model,
            messages=messages,
            stream=True,
            temperature=0.3,
        ):
            yield chunk.choices[0].delta.content or ""


# ---------------------------------------------------------------------------
# Non-streaming call (used by the query classifier)
# ---------------------------------------------------------------------------

def call_llm(provider_or_client, messages: list[dict], model: str = None, max_tokens: int = None) -> str:
    """
    Single-shot (non-streaming) LLM call. Returns the full response as a string.
    Used by the classifier which needs a short, deterministic one-word answer.

    Args:
        provider_or_client: OLLAMA sentinel or OpenAI client.
        messages:           List of {role, content} dicts.
        model:              Model name override.
        max_tokens:         Token limit (OpenAI only; ignored for Ollama).

    Returns:
        str — full response text.
    """
    if provider_or_client == OLLAMA:
        active_model = model or OLLAMA_MODEL
        response = _ollama.chat(
            model=active_model,
            messages=messages,
            stream=False,
            options={"temperature": 0},   # deterministic for classification
            keep_alive="30m",
        )
        return response["message"]["content"].strip()

    else:
        active_model = model or OPENAI_MODEL
        kwargs = dict(model=active_model, messages=messages, temperature=0, stream=False)
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        response = provider_or_client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()
