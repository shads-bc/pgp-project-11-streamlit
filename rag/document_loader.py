"""
rag/document_loader.py
----------------------
Handles text extraction from uploaded files (PDF or TXT)
and splits the extracted text into overlapping chunks for embedding.
"""

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Chunk parameters — 500 chars per chunk, 50-char overlap to avoid losing sentence context
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_pdf(file) -> str:
    """
    Extract all text from a PDF file object (Streamlit UploadedFile or file-like).
    Reads every page and concatenates the text.
    """
    text = ""
    pdf = fitz.open(stream=file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text


def load_txt(file) -> str:
    """
    Read plain text from a .txt file object.
    Tries UTF-8 first, falls back to latin-1 to handle special characters.
    """
    raw = file.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def load_file(file) -> str:
    """
    Dispatch to the correct loader based on file extension.
    Supports PDF and TXT. Returns raw extracted text.
    """
    name = file.name.lower() if hasattr(file, "name") else ""
    if name.endswith(".pdf"):
        return load_pdf(file)
    return load_txt(file)


def chunk_text(text: str) -> list[str]:
    """
    Split a long text string into overlapping chunks using LangChain's
    RecursiveCharacterTextSplitter. Returns a list of chunk strings.

    The recursive splitter tries to break on paragraph boundaries (\n\n),
    then lines (\n), then spaces — preserving semantic coherence.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)
    return chunks
