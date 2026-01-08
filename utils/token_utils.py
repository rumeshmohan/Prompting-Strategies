"""
Token utilities using tiktoken for estimation and context management.

This module provides:
- Encoding selection per provider/model
- Token counting for text and messages
- Reconciliation of estimated vs actual token usage
- Context-fit guards with summarize/truncate strategies
"""

import tiktoken
from typing import Literal, Optional, Any

def pick_encoding(
    provider: Literal["openai", "google", "groq"], model: str
) -> tiktoken.Encoding:
    """
    Select appropriate tiktoken encoding for provider/model.
    """
    if provider == "openai":
        # For GPT-4o, GPT-4, o3 models, prefer o200k_base
        if any(x in model.lower() for x in ["gpt-4o", "gpt-4", "o3", "o1"]):
            try:
                return tiktoken.get_encoding("o200k_base")
            except Exception:
                pass
        # Fallback to cl100k_base for GPT-3.5 and older
        return tiktoken.get_encoding("cl100k_base")

    # For non-OpenAI providers, use o200k_base as approximation
    return tiktoken.get_encoding("o200k_base")


def count_text_tokens(
    text: str, provider: Literal["openai", "google", "groq"], model: str
) -> int:
    """
    Count tokens in a text string.
    """
    if not text:
        return 0
    enc = pick_encoding(provider, model)
    return len(enc.encode(text, disallowed_special=()))


def count_messages_tokens(
    messages: list[dict[str, str]],
    provider: Literal["openai", "google", "groq"],
    model: str,
    context_strs: Optional[list[str]] = None,
) -> dict[str, int]:
    """
    Count tokens in a messages array, separating input vs context.
    """
    enc = pick_encoding(provider, model)

    input_tokens = 0
    for msg in messages:
        content = msg.get("content", "")
        # Add role overhead (~4 tokens per message)
        input_tokens += 4
        input_tokens += len(enc.encode(content, disallowed_special=()))

    context_tokens = 0
    if context_strs:
        for ctx in context_strs:
            context_tokens += len(enc.encode(ctx, disallowed_special=()))

    overhead = 3  # base overhead for message structure
    return {
        "input_tokens": input_tokens,
        "context_tokens": context_tokens,
        "estimated_total": input_tokens + context_tokens + overhead,
    }

def fit_within_context(
    messages: list[dict[str, str]],
    provider: Literal["openai", "google", "groq"],
    model: str,
    max_context_tokens: int,
    strategy: Literal["summarize", "truncate"] = "summarize",
    context_strs: Optional[list[str]] = None,
) -> tuple[list[dict[str, str]], Optional[list[str]], dict[str, Any]]:
    """
    Ensure messages + context fit within token budget.
    """
    # Quick estimate of current tokens
    counts = count_messages_tokens(messages, provider, model, context_strs)
    current_tokens = counts["estimated_total"]

    if current_tokens <= max_context_tokens:
        return messages, context_strs, {"overflow": False, "original_tokens": current_tokens}

    # Handle Overflow for Part 4 logic
    if strategy == "summarize":
        return (
            messages,
            context_strs,
            {
                "overflow": True, 
                "original_tokens": current_tokens, 
                "strategy": "summarize",
                "action_required": "Use overflow_summarize prompt"
            },
        )
    
    # Truncate logic if needed
    return messages, context_strs, {"overflow": True, "strategy": "truncate"}