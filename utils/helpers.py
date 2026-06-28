"""
utils/helpers.py
----------------
Utility functions shared across the application.
"""

# How many recent conversation turns to include in prompts for context awareness
HISTORY_WINDOW = 6  # last 3 user + 3 assistant messages


def format_chat_history(messages: list[dict], window: int = HISTORY_WINDOW) -> str:
    """
    Convert recent chat history (list of {role, content} dicts) to a
    plain-text string for injection into prompts.

    Only the last `window` messages are included to keep prompts concise
    while still supporting follow-up queries.

    Args:
        messages: Full chat history from st.session_state.messages
        window:   Number of most-recent messages to include

    Returns:
        Multi-line string of "User: ..." / "Assistant: ..." pairs.
    """
    recent = messages[-window:] if len(messages) > window else messages
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def format_retrieved_docs(docs: list[str]) -> str:
    """
    Join a list of retrieved text chunks into a single formatted string
    with numbered sections, ready for insertion into a prompt.

    Args:
        docs: List of raw text strings from vector_store.retrieve_docs()

    Returns:
        Numbered multi-section string.
    """
    if not docs:
        return "No relevant documents found."
    sections = [f"[Excerpt {i+1}]\n{doc.strip()}" for i, doc in enumerate(docs)]
    return "\n\n".join(sections)


def build_source_hint(docs: list[str]) -> str:
    """
    Produce a short confidence/source hint displayed below each response.
    Shows how many document excerpts were used to ground the answer.

    Args:
        docs: List of retrieved text chunks

    Returns:
        A short italic-friendly string for display in the UI.
    """
    n = len(docs)
    if n == 0:
        return "No document context was available for this response."
    return f"Based on {n} excerpt(s) retrieved from the loaded knowledge base."


def get_query_type_label(query_type: str) -> tuple[str, str]:
    """
    Return a display label and colour for the query type badge in the UI.

    Returns:
        (label string, Streamlit colour name)
    """
    mapping = {
        "TROUBLESHOOTING": ("Troubleshooting", "red"),
        "COMPARISON": ("Comparison", "blue"),
        "GENERAL": ("General", "green"),
    }
    return mapping.get(query_type, ("Unknown", "gray"))
