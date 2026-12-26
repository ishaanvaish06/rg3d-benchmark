from collections import Counter
import json
import re
import string
from src.llm.client import UnifiedLLMClient


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punct)
    return " ".join(no_articles.split())


def exact_match(pred: str, gold: str) -> int:
    return 1 if _normalize_text(pred) == _normalize_text(gold) else 0


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = _normalize_text(pred).split()
    gold_tokens = _normalize_text(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def check_stale_evidence(
    retrieved_sources: list[str],
    pred: str,
    stale_answer: str | None,
    valid_doc_ids: set[str],
) -> int:
    if any(src not in valid_doc_ids for src in retrieved_sources):
        return 1
    if stale_answer and stale_answer.strip() and stale_answer.lower() in pred.lower():
        return 1
    return 0


def llm_judge_score(
    question: str,
    gold: str,
    pred: str,
    context: str,
    client: UnifiedLLMClient,
    method: str,
    version: str,
) -> dict:
    prompt = (
        "You are an impartial evaluator. Return ONLY valid JSON with keys "
        '"correct" (0 or 1) and "faithfulness" (float between 0.0 and 1.0).\n'
        f"Question: {question}\n"
        f"Gold Answer: {gold}\n"
        f"Predicted Answer: {pred}\n"
        f"Retrieved Context: {context}\n"
        'JSON:'
    )
    response = client.generate(prompt=prompt, method=method, phase="judge", doc_version=version)
    raw = response.text.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            correct = 1 if int(parsed.get("correct", 0)) == 1 else 0
            faithfulness = float(parsed.get("faithfulness", 0.0))
            faithfulness = max(0.0, min(1.0, faithfulness))
            return {"correct": correct, "faithfulness": faithfulness}
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    fallback_correct = 1 if (exact_match(pred, gold) == 1 or gold.lower() in pred.lower()) else 0
    fallback_faithfulness = 1.0 if context.strip() else 0.0
    return {"correct": fallback_correct, "faithfulness": fallback_faithfulness}


def cohen_kappa(labels_a: list[int], labels_b: list[int]) -> float:
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have the same length.")
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a.keys()) | set(counts_b.keys())
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if 1.0 - expected == 0.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)
