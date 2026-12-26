import argparse
import json
from pathlib import Path
import pandas as pd
import yaml
from src.eval.metrics import check_stale_evidence, llm_judge_score
from src.llm.client import UnifiedLLMClient
from src.methods.dsp_graphrag import DSPGraphRAG
from src.methods.full_graphrag import FullGraphRAG
from src.methods.long_context import LongContextRAG
from src.methods.vector_rag import VectorRAG

CSV_COLUMNS = [
    "q_id",
    "q_type",
    "method",
    "correct",
    "index_tokens",
    "query_tokens",
    "update_tokens",
    "doc_version",
    "stale_evidence",
    "faithfulness",
    "latency_ms",
    "seed",
]


def _load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_method(name: str, llm_client: UnifiedLLMClient, config: dict, use_mock_embedder: bool):
    chunk_size = config.get("chunk_size", 256)
    chunk_overlap = config.get("chunk_overlap", 32)
    if name == "vector_rag":
        return VectorRAG(
            llm_client=llm_client,
            embedding_model=config.get("embedding_model", "BAAI/bge-m3"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=config.get("top_k", 5),
            use_mock_embedder=use_mock_embedder,
        )
    if name == "full_graphrag":
        return FullGraphRAG(
            llm_client=llm_client,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if name == "dsp_graphrag":
        return DSPGraphRAG(
            llm_client=llm_client,
            embedding_model=config.get("embedding_model", "BAAI/bge-m3"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            alias_similarity_threshold=config.get("alias_similarity_threshold", 0.88),
            use_mock_embedder=use_mock_embedder,
        )
    if name == "long_context":
        return LongContextRAG(llm_client=llm_client)
    raise ValueError(f"Unknown method: {name}")


def _score_question(
    q: dict,
    res: dict,
    valid_doc_ids: set[str],
    llm_client: UnifiedLLMClient,
    method_name: str,
    version: str,
) -> tuple[int, int, float]:
    sources = res.get("retrieved_sources", [])
    stale_evidence = check_stale_evidence(sources, res["answer"], q.get("stale_answer"), valid_doc_ids)
    judge = llm_judge_score(
        question=q["question"],
        gold=q["gold_answer"],
        pred=res["answer"],
        context=", ".join(sources),
        client=llm_client,
        method=method_name,
        version=version,
    )
    return judge["correct"], stale_evidence, judge["faithfulness"]


def _checkpoint_rows(rows: list[dict], results_path: Path) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(results_path, index=False)


def run_benchmark(
    backend: str | None = None,
    config_path: str | Path = "configs/default.yaml",
    data_dir: str | Path = "data/processed/toy_corpus",
    resume: bool = False,
) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    corpus_dir = Path(data_dir)
    snapshots = {
        "t0": _load_json(corpus_dir / "t0.json"),
    }
    for ver in ("t1", "t2"):
        p = corpus_dir / f"{ver}.json"
        if p.exists():
            snapshots[ver] = _load_json(p)
    snap_by_id = {ver: {d["doc_id"]: d for d in docs} for ver, docs in snapshots.items()}
    events_path = corpus_dir / "events.json"
    events = _load_json(events_path) if events_path.exists() else []
    questions = _load_json(corpus_dir / "questions.json")

    active_backend = backend or config.get("backend", "ollama")
    use_mock_embedder = active_backend == "mock"
    seeds = config.get("seeds", [42])
    methods = ["vector_rag", "full_graphrag", "dsp_graphrag", "long_context"]

    results_path = Path(config.get("results_path", "results/results.csv"))
    rows: list[dict] = []
    done_keys: set[tuple[str, int, str]] = set()
    if resume and results_path.exists():
        existing_df = pd.read_csv(results_path)
        rows = existing_df.to_dict(orient="records")
        done_keys = {(str(r["method"]), int(r["seed"]), str(r["q_id"])) for r in rows}

    llm_client = UnifiedLLMClient(config_path=config_path, backend=active_backend)

    for seed in seeds:
        for method_name in methods:
            llm_client.reset_totals()
            model = _build_method(method_name, llm_client, config, use_mock_embedder)

            model.index(snapshots["t0"], "t0")
            for q in [q for q in questions if q["snapshot"] == "t0"]:
                if (method_name, int(seed), str(q["q_id"])) in done_keys:
                    continue
                res = model.answer(q["question"], "t0")
                correct, stale_ev, faithfulness = _score_question(
                    q, res, set(snap_by_id["t0"].keys()), llm_client, method_name, "t0"
                )
                idx_t = llm_client.get_totals(method_name, "index")
                upd_t = llm_client.get_totals(method_name, "update")
                rows.append(
                    {
                        "q_id": q["q_id"],
                        "q_type": q["q_type"],
                        "method": method_name,
                        "correct": correct,
                        "index_tokens": idx_t["input_tokens"] + idx_t["output_tokens"],
                        "query_tokens": res["query_tokens"],
                        "update_tokens": upd_t["input_tokens"] + upd_t["output_tokens"],
                        "doc_version": "t0",
                        "stale_evidence": stale_ev,
                        "faithfulness": faithfulness,
                        "latency_ms": res["latency_ms"],
                        "seed": seed,
                    }
                )
                done_keys.add((method_name, int(seed), str(q["q_id"])))
                _checkpoint_rows(rows, results_path)

            for transition, ver in [("t0->t1", "t1"), ("t1->t2", "t2")]:
                if ver not in snapshots:
                    continue
                for ev in [e for e in events if e["transition"] == transition]:
                    payload = {"op": ev["op"], "doc_id": ev["doc_id"]}
                    if ev["op"] in {"ADD", "MODIFY"}:
                        payload["text"] = snap_by_id[ver][ev["doc_id"]]["text"]
                    model.apply_event(payload, ver)

                for q in [q for q in questions if q["snapshot"] == ver]:
                    if (method_name, int(seed), str(q["q_id"])) in done_keys:
                        continue
                    res = model.answer(q["question"], ver)
                    correct, stale_ev, faithfulness = _score_question(
                        q, res, set(snap_by_id[ver].keys()), llm_client, method_name, ver
                    )
                    idx_t = llm_client.get_totals(method_name, "index")
                    upd_t = llm_client.get_totals(method_name, "update")
                    rows.append(
                        {
                            "q_id": q["q_id"],
                            "q_type": q["q_type"],
                            "method": method_name,
                            "correct": correct,
                            "index_tokens": idx_t["input_tokens"] + idx_t["output_tokens"],
                            "query_tokens": res["query_tokens"],
                            "update_tokens": upd_t["input_tokens"] + upd_t["output_tokens"],
                            "doc_version": ver,
                            "stale_evidence": stale_ev,
                            "faithfulness": faithfulness,
                            "latency_ms": res["latency_ms"],
                            "seed": seed,
                        }
                    )
                    done_keys.add((method_name, int(seed), str(q["q_id"])))
                    _checkpoint_rows(rows, results_path)

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    results_path = Path(config.get("results_path", "results/results.csv"))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path, index=False)

    summary = (
        df.groupby("method", as_index=False)
        .agg(
            mean_accuracy=("correct", "mean"),
            mean_stale_rate=("stale_evidence", "mean"),
            total_index=("index_tokens", "max"),
            total_update=("update_tokens", "max"),
            total_query=("query_tokens", "sum"),
        )
    )
    summary["total_tokens"] = summary["total_index"] + summary["total_update"] + summary["total_query"]
    print(summary[["method", "mean_accuracy", "mean_stale_rate", "total_tokens"]].to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["mock", "ollama"], default=None)
    parser.add_argument("--data-dir", default="data/processed/toy_corpus")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_benchmark(backend=args.backend, data_dir=args.data_dir, resume=args.resume)
