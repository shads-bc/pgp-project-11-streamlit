"""
classifier/query_classifier.py
--------------------------------
Classifies a user query into one of three types using an LLM call.
Falls back to keyword-based rules if the LLM call fails.

Query types:
  TROUBLESHOOTING  — device problems, errors, resets, fixes
  COMPARISON       — comparing two or more products/models/features
  GENERAL          — general knowledge, how-to, definitions, explanations
"""

from llm.openai_client import call_llm, OLLAMA

# Valid query type labels
QUERY_TYPES = ("TROUBLESHOOTING", "COMPARISON", "GENERAL")

# System prompt for the classifier — instructs the LLM to output one word only
CLASSIFIER_SYSTEM_PROMPT = """You are a query classifier for a consumer electronics support system.

Classify the user query into exactly ONE of these categories:
- TROUBLESHOOTING: Device problems, errors, fixes, resets, overheating, connectivity issues
- COMPARISON: Comparing two or more products, models, or features side by side
- GENERAL: General knowledge, definitions, how-to explanations, FAQs, warranty info

Rules:
- Respond with ONE WORD only: TROUBLESHOOTING, COMPARISON, or GENERAL
- Do not add punctuation, explanation, or any other text
- If unsure, default to GENERAL"""


def _keyword_fallback(query: str) -> str:
    """
    Simple keyword-based classification used when the LLM call fails.
    Not perfect, but ensures the app never crashes due to a failed API call.
    """
    q = query.lower()
    comparison_keywords = ["compare", "vs", "versus", "difference", "better", "which is"]
    troubleshoot_keywords = [
        "not working", "issue", "problem", "error", "fix", "repair",
        "reset", "overheat", "crash", "slow", "drain", "broken", "restart",
        "failed", "troubleshoot", "how to fix", "not responding",
    ]
    if any(k in q for k in comparison_keywords):
        return "COMPARISON"
    if any(k in q for k in troubleshoot_keywords):
        return "TROUBLESHOOTING"
    return "GENERAL"


def classify_query(provider_or_client, query: str, chat_history: str = "", model: str = None) -> str:
    """
    Classify a user query using an LLM call.

    Passes the last few turns of chat history so follow-up queries
    (e.g. "What about the battery?") are classified in context.

    Args:
        provider_or_client: OLLAMA sentinel string or an OpenAI client object.
        query:              The user's current message.
        chat_history:       Formatted string of recent conversation turns.
        model:              Model name override (defaults per provider if None).

    Returns:
        One of "TROUBLESHOOTING", "COMPARISON", or "GENERAL"
    """
    # Include recent history so follow-ups are classified correctly
    context_block = ""
    if chat_history.strip():
        context_block = f"\n\nRecent conversation context:\n{chat_history}\n"

    user_message = f"{context_block}User query: {query}"

    try:
        # call_llm handles both OpenAI and Ollama internally
        label = call_llm(
            provider_or_client,
            messages=[
                {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            model=model,
            max_tokens=10,      # OpenAI only — keeps response to one word
        ).upper()

        # Validate — if the model returns something unexpected, fall back
        if label in QUERY_TYPES:
            return label
        # Partial match guard (e.g. model returns "TROUBLESHOOTING." with a dot)
        for qt in QUERY_TYPES:
            if qt in label:
                return qt

    except Exception:
        pass  # Network error, quota exceeded, etc. — use keyword fallback

    return _keyword_fallback(query)
