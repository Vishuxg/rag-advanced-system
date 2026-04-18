from __future__ import annotations

def answer_prompt(query, context):
    return f"""
Answer the question using ONLY the context below.

If the answer is not in the context, say: "Not found in documents"

Context:
{context}

Question:
{query}

Answer:
"""