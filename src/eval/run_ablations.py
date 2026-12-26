import argparse
import json
from pathlib import Path
import pandas as pd
import yaml
from src.eval.metrics import check_stale_evidence, llm_judge_score
from src.llm.client import UnifiedLLMClient
from src.methods.dsp_graphrag import DSPGraphRAG

ABLATION_CONFIGS = [
    ("full_dsp", {}),
    ("no_provenance_delete", {"use_provenance_delete": False}),
    ("no_delta_diff", {"use_delta_diff": False}),
    ("no_conflict_invalidation", {"use_conflict_invalidation": False}),
    ("no_alias_guard", {"use_alias_guard": False}),
]

ABLATION_COLUMNS = [
    "config",
    "mean_correct",
    "mean_stale_evidence",
    "mean_faithfulness",
    "index_tokens",
    "update_tokens",
    "query_tokens",
    "total_tokens",
]


def _load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_snapshot(
    model: DSPGraphRAG,
    llm_client: UnifiedLLMClient,
    questions: list[dict],
    valid_doc_ids: set[str],
    version: str,
) -> list[dict]:
    rows = []
    for q in [item for item in questions if item["snapshot"] == version]:
        res = model.answer(q["question"], version)
        sources = res.get("retrieved_sources", [])
        stale_ev = check_stale_evidence(sources, res["answer"], q.get("stale_answer"), valid_doc_ids)
        judge = llm_judge_score(
            question=q["question"],
            gold=q["gold_answer"],
            pred=res["answer"],
            context=", ".join(sources),
            client=llm_client,
            method="dsp_graphrag",
            version=version,
        )
        rows.append(
            {
                "correct": judge["correct"],
                "stale_evidence": stale_ev,
                "faithfulness": judge["faithfulness"],
                "query_tokens": res["query_tokens"],
            }
        )
    return rows


def run_ablations(backend: str | None = None, config_path: str | Path = "configs/default.yaml") -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    corpus_dir = Path("data/processed/toy_corpus")
    snapshots = {
        "t0": _load_json(corpus_dir / "t0.json"),
        "t1": _load_json(corpus_dir / "t1.json"),
        "t2": _load_json(corpus_dir / "t2.json"),
    }
    snap_by_id = {ver: {d["doc_id"]: d for d in docs} for ver, docs in snapshots.items()}
    events = _load_json(corpus_dir / "events.json")
    questions = _load_json(corpus_dir / "questions.json")

    active_backend = backend or config.get("backend", "ollama")
    use_mock_embedder = active_backend == "mock"
    llm_client = UnifiedLLMClient(config_path=config_path, backend=active_backend)

    summary_rows = []
    for cfg_name, flags in ABLATION_CONFIGS:
        llm_client.reset_totals()
        model = DSPGraphRAG(
            llm_client=llm_client,
            embedding_model=config.get("embedding_model", "BAAI/bge-m3"),
            chunk_size=config.get("chunk_size", 256),
            chunk_overlap=config.get("chunk_overlap", 32),
            alias_similarity_threshold=config.get("alias_similarity_threshold", 0.88),
            use_mock_embedder=use_mock_embedder,
            **flags,
        )

        model.index(snapshots["t0"], "t0")
        q_rows = _evaluate_snapshot(model, llm_client, questions, set(snap_by_id["t0"].keys()), "t0")

        for transition, ver in [("t0->t1", "t1"), ("t1->t2", "t2")]:
            for ev in [e for e in events if e["transition"] == transition]:
                payload = {"op": ev["op"], "doc_id": ev["doc_id"]}
                if ev["op"] in {"ADD", "MODIFY"}:
                    payload["text"] = snap_by_id[ver][ev["doc_id"]]["text"]
                model.apply_event(payload, ver)
            q_rows.extend(_evaluate_snapshot(model, llm_client, questions, set(snap_by_id[ver].keys()), ver))

        q_df = pd.DataFrame(q_rows)
        idx_t = llm_client.get_totals("dsp_graphrag", "index")
        upd_t = llm_client.get_totals("dsp_graphrag", "update")
        index_tokens = idx_t["input_tokens"] + idx_t["output_tokens"]
        update_tokens = upd_t["input_tokens"] + upd_t["output_tokens"]
        query_tokens = int(q_df["query_tokens"].sum()) if not q_df.empty else 0

        summary_rows.append(
            {
                "config": cfg_name,
                "mean_correct": float(q_df["correct"].mean()) if not q_df.empty else 0.0,
                "mean_stale_evidence": float(q_df["stale_evidence"].mean()) if not q_df.empty else 0.0,
                "mean_faithfulness": float(q_df["faithfulness"].mean()) if not q_df.empty else 0.0,
                "index_tokens": index_tokens,
                "update_tokens": update_tokens,
                "query_tokens": query_tokens,
                "total_tokens": index_tokens + update_tokens + query_tokens,
            }
        )

    df = pd.DataFrame(summary_rows, columns=ABLATION_COLUMNS)
    out_path = Path("results/ablations.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["mock", "ollama"], default=None)
    args = parser.parse_args()
    run_ablations(backend=args.backend)
