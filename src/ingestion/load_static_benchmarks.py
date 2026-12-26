import argparse
import json
from pathlib import Path
import random


def _load_hotpotqa(limit: int, seed: int) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    selected = [ds[i] for i in indices[:limit]]

    docs_by_id: dict[str, dict] = {}
    questions: list[dict] = []
    for idx, row in enumerate(selected):
        titles = row["context"]["title"]
        sentences_list = row["context"]["sentences"]
        for title, sents in zip(titles, sentences_list):
            doc_id = f"hp_{title.replace(' ', '_')[:48]}"
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "doc_id": doc_id,
                    "title": title,
                    "text": " ".join(sents),
                }
        questions.append(
            {
                "q_id": f"hp_q{idx}",
                "q_type": "multi_hop" if row.get("type") == "bridge" else "single_fact",
                "snapshot": "t0",
                "question": row["question"],
                "gold_answer": row["answer"],
                "stale_answer": None,
            }
        )
    return list(docs_by_id.values()), questions


def _load_multihop_rag(limit: int, seed: int) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    selected = [ds[i] for i in indices[:limit]]

    docs_by_id: dict[str, dict] = {}
    questions: list[dict] = []
    for idx, row in enumerate(selected):
        for ev_idx, ev in enumerate(row.get("evidence_list", [])):
            title = ev.get("title") or f"doc_{idx}_{ev_idx}"
            doc_id = f"mh_{abs(hash(title)) % 10**8}"
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "doc_id": doc_id,
                    "title": title,
                    "text": ev.get("fact", ""),
                }
        questions.append(
            {
                "q_id": f"mh_q{idx}",
                "q_type": row.get("question_type", "multi_hop"),
                "snapshot": "t0",
                "question": row["query"],
                "gold_answer": row["answer"],
                "stale_answer": None,
            }
        )
    return list(docs_by_id.values()), questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["hotpotqa", "multihop_rag"], required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.dataset == "hotpotqa":
            docs, questions = _load_hotpotqa(args.limit, args.seed)
        else:
            docs, questions = _load_multihop_rag(args.limit, args.seed)
    except Exception as exc:
        raise SystemExit(
            f"Failed to load '{args.dataset}' via HuggingFace datasets ({exc}). "
            "Ensure internet access is available or pre-populate data/processed/."
        ) from exc

    out_dir = Path("data/processed") / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t0.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")
    (out_dir / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"Wrote {len(docs)} docs and {len(questions)} questions to {out_dir}")


if __name__ == "__main__":
    main()
