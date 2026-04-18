from __future__ import annotations


def rewrite_query(query: str) -> str:
    query = query.strip()
    if not query:
        return query

    prefixes = [
        "Answer the following question using the most relevant information:",
        "Retrieve supporting context for:",
        "Find the best evidence for:",
    ]

    # Simple, deterministic rewrite for reliability.
    return f"{prefixes[0]} {query}"