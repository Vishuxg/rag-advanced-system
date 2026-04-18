from __future__ import annotations

from collections import Counter
from typing import List, Dict, Any
import re


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def token_f1(pred: str, truth: str) -> float:
    pred_toks = normalize(pred).split()
    truth_toks = normalize(truth).split()

    if not pred_toks or not truth_toks:
        return 0.0

    common = Counter(pred_toks) & Counter(truth_toks)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_toks)
    recall = num_same / len(truth_toks)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, truth: str) -> int:
    return int(normalize(pred) == normalize(truth))


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids) & set(relevant_ids)) / len(set(relevant_ids))


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    relevant = set(relevant_ids)
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0