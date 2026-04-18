from __future__ import annotations

from pathlib import Path
import json
from statistics import mean

from app.core.pipeline import RAGPipeline
from evaluation.metrics import token_f1, exact_match, recall_at_k, mrr
from app.utils.helpers import load_json
from app.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate(
    test_queries_path: str | Path = "evaluation/test_queries.json",
    ground_truth_path: str | Path = "evaluation/ground_truth.json",
):
    pipeline = RAGPipeline()

    test_queries = load_json(test_queries_path)
    ground_truth = load_json(ground_truth_path)

    gt_by_query = {item["query"]: item for item in ground_truth}

    answer_f1_scores = []
    answer_em_scores = []
    recall_scores = []
    mrr_scores = []

    for sample in test_queries:
        query = sample["query"]
        result = pipeline.answer(query)

        gt = gt_by_query.get(query, {})
        truth_answer = gt.get("answer", "")
        relevant_docs = gt.get("relevant_docs", [])

        pred_answer = result["answer"]
        retrieved_ids = [x["id"] for x in result["retrieved"]]

        answer_f1_scores.append(token_f1(pred_answer, truth_answer))
        answer_em_scores.append(exact_match(pred_answer, truth_answer))
        recall_scores.append(recall_at_k(retrieved_ids, relevant_docs))
        mrr_scores.append(mrr(retrieved_ids, relevant_docs))

        logger.info(f"Q: {query}")
        logger.info(f"F1={answer_f1_scores[-1]:.3f} EM={answer_em_scores[-1]} Recall@K={recall_scores[-1]:.3f} MRR={mrr_scores[-1]:.3f}")

    summary = {
        "avg_answer_f1": mean(answer_f1_scores) if answer_f1_scores else 0.0,
        "avg_exact_match": mean(answer_em_scores) if answer_em_scores else 0.0,
        "avg_recall_at_k": mean(recall_scores) if recall_scores else 0.0,
        "avg_mrr": mean(mrr_scores) if mrr_scores else 0.0,
        "num_samples": len(test_queries),
    }

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    evaluate()