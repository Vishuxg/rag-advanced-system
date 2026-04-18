from __future__ import annotations

from typing import List


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 80):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        # 🔥 FILTER BAD CHUNKS HERE
        if len(chunk.split()) < 20:
            start += (chunk_size - overlap)
            continue

        chunks.append(chunk)

        start += (chunk_size - overlap)

    return chunks