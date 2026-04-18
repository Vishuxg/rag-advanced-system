from __future__ import annotations

import re
from app.utils.helpers import normalize_whitespace


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"\n+", " ", text)
    text = normalize_whitespace(text)
    return text


def is_useful_text(text: str, min_len: int = 30) -> bool:
    return bool(text and len(text.strip()) >= min_len)