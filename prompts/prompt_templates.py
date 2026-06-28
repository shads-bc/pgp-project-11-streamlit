"""
prompts/prompt_templates.py
----------------------------
One prompt builder per query type.  Each function returns a list of
OpenAI-style message dicts ready to pass directly to chat.completions.create().

Routing logic (in app.py):
  TROUBLESHOOTING → build_troubleshooting_prompt()
  COMPARISON      → build_comparison_prompt()
  GENERAL         → build_general_prompt()

Shared rules in every prompt:
  - Ground answers ONLY in the retrieved documents
  - Cite the source with "Based on the provided documents…"
  - Acknowledge uncertainty honestly; do not hallucinate
"""


# ---------------------------------------------------------------------------
# Shared guardrail appended to every system prompt
# ---------------------------------------------------------------------------

_SHARED_RULES = """
STRICT RULES (apply to every response):
- Use ONLY the information from the provided document context below.
- Do NOT use external or general knowledge.
- Always begin your answer with: "Based on the provided documents, ..."
- If the answer is not found in the documents, say: "This information is not available in the provided documents."
- Do NOT hallucinate product specs, steps, or recommendations.
- Keep the response concise and well-structured.
"""


# ---------------------------------------------------------------------------
# 1. TROUBLESHOOTING prompt
# ---------------------------------------------------------------------------

def build_troubleshooting_prompt(
    retrieved_docs: str,
    chat_history: str,
    query: str,
) -> list[dict]:
    """
    Build a prompt that produces a step-by-step troubleshooting response.

    Expected output format:
      **Possible Causes**
      **Step-by-Step Solution**
      **When to Escalate**
    """
    system = f"""You are an expert consumer electronics support agent.
Your task is to help diagnose and resolve device issues.

When answering, ALWAYS structure your response in exactly this format:

**Possible Causes**
- List the likely reasons for the issue

**Step-by-Step Solution**
1. First step
2. Second step
...

**When to Escalate**
- Describe the situations where the user should contact support or a service centre
{_SHARED_RULES}"""

    user = f"""Document Context (retrieved from knowledge base):
{retrieved_docs}

Recent Conversation:
{chat_history}

Support Query:
{query}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# 2. COMPARISON prompt
# ---------------------------------------------------------------------------

def build_comparison_prompt(
    retrieved_docs: str,
    chat_history: str,
    query: str,
) -> list[dict]:
    """
    Build a prompt that produces a structured product comparison response.

    Expected output format:
      **Feature Comparison Table**
      **Key Differences**
      **Recommendation**
    """
    system = f"""You are a consumer electronics product specialist.
Your task is to provide clear, structured product comparisons.

When answering, ALWAYS structure your response in exactly this format:

**Feature Comparison Table**
| Feature | Product A | Product B |
|---------|-----------|-----------|
| ...     | ...       | ...       |

**Key Differences**
- Highlight the most important distinctions

**Recommendation**
- Provide a clear, actionable recommendation based on use case
{_SHARED_RULES}"""

    user = f"""Document Context (retrieved from knowledge base):
{retrieved_docs}

Recent Conversation:
{chat_history}

Comparison Query:
{query}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# 3. GENERAL prompt
# ---------------------------------------------------------------------------

def build_general_prompt(
    retrieved_docs: str,
    chat_history: str,
    query: str,
) -> list[dict]:
    """
    Build a prompt for general knowledge or how-to questions.

    Expected output format:
      **Direct Answer**
      **Explanation**
      **Additional Notes** (optional)
    """
    system = f"""You are a knowledgeable consumer electronics support assistant.
Your task is to answer general questions clearly and concisely.

When answering, ALWAYS structure your response in exactly this format:

**Direct Answer**
One or two sentence direct answer to the question.

**Explanation**
A more detailed explanation with context.

**Additional Notes** (include only if relevant)
- Any extra tips, caveats, or related information
{_SHARED_RULES}"""

    user = f"""Document Context (retrieved from knowledge base):
{retrieved_docs}

Recent Conversation:
{chat_history}

Question:
{query}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Router: map query type to the correct builder
# ---------------------------------------------------------------------------

PROMPT_BUILDERS = {
    "TROUBLESHOOTING": build_troubleshooting_prompt,
    "COMPARISON": build_comparison_prompt,
    "GENERAL": build_general_prompt,
}


def build_prompt(query_type: str, retrieved_docs: str, chat_history: str, query: str) -> list[dict]:
    """
    Select and call the correct prompt builder based on query_type.

    Args:
        query_type:    One of TROUBLESHOOTING / COMPARISON / GENERAL
        retrieved_docs: Joined text from FAISS similarity search results
        chat_history:  Formatted string of recent chat turns
        query:         The user's current question

    Returns:
        List of message dicts for OpenAI chat completions.
    """
    builder = PROMPT_BUILDERS.get(query_type, build_general_prompt)
    return builder(retrieved_docs, chat_history, query)
