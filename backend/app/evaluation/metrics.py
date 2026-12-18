from __future__ import annotations

from collections import defaultdict

from backend.app.evaluation.dataset import EvaluationCase


def metrics_for_case(case: EvaluationCase, ranked_ids: list[int]) -> dict[str, float]:
    """Compute standard IR metrics for one evaluation case via ``norma.eval``."""
    # Lazy import preserves ``python -S`` module-import isolation tested by hybrid_eval.
    from norma.eval import hit_rate_at_k, ndcg_at_k, recall_at_k, reciprocal_rank

    ranked_str = [str(asset_id) for asset_id in dict.fromkeys(ranked_ids)]
    relevant_str = frozenset(str(asset_id) for asset_id in case.relevant_asset_ids)
    result: dict[str, float] = {}
    for k in (1, 5, 10):
        result[f"recall_at_{k}"] = recall_at_k(ranked_str, relevant_str, k)
        result[f"hit_at_{k}"] = hit_rate_at_k(ranked_str, relevant_str, k)
    result["mrr"] = reciprocal_rank(ranked_str, relevant_str)
    result["ndcg_at_10"] = ndcg_at_k(ranked_str, relevant_str, 10)
    return result


def aggregate_metrics(rows: list[tuple[EvaluationCase, list[int]]]) -> dict[str, object]:
    by_category: dict[str, list[dict[str, float]]] = defaultdict(list)
    all_rows: list[dict[str, float]] = []
    for case, ranked_ids in rows:
        values = metrics_for_case(case, ranked_ids)
        all_rows.append(values)
        by_category[case.category].append(values)
    return {
        "queries": len(all_rows),
        "overall": _average(all_rows),
        "by_category": {category: _average(values) for category, values in sorted(by_category.items())},
    }


def _average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: round(sum(row[key] for row in rows) / len(rows), 4) for key in rows[0]}
