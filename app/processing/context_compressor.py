from typing import List, Dict
def compress_context(query, docs, max_chars=1200):
    texts = []

    for doc in docs[:4]:  # only top 4 docs
        text = doc.get("text", "")
        if text:
            texts.append(text)

    return "\n\n".join(texts)[:max_chars]