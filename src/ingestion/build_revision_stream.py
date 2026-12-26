import argparse
import json
from pathlib import Path
import requests

DEFAULT_PAGES = [
    "Retrieval-augmented_generation",
    "Large_language_model",
    "Knowledge_graph",
]
MEDIAWIKI_API = "https://en.wikipedia.org/w/api.php"


def _fetch_revisions(title: str, limit: int = 3) -> list[dict]:
    params = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
        "rvlimit": limit,
        "format": "json",
        "formatversion": "2",
    }
    resp = requests.get(MEDIAWIKI_API, params=params, timeout=20, headers={"User-Agent": "rg3d-benchmark/1.0"})
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", [])
    if not pages or "revisions" not in pages[0]:
        return []
    revs = list(reversed(pages[0]["revisions"]))
    return [
        {
            "doc_id": f"wiki_{title.lower()}",
            "title": title.replace("_", " "),
            "text": r.get("slots", {}).get("main", {}).get("content", "")[:2000],
            "timestamp": r.get("timestamp", ""),
        }
        for r in revs
    ]


def build_from_wikipedia(pages: list[str], out_dir: Path) -> None:
    snapshots: dict[str, list[dict]] = {"t0": [], "t1": [], "t2": []}
    events: list[dict] = []

    for idx, title in enumerate(pages):
        revs = _fetch_revisions(title, limit=3)
        if len(revs) < 3:
            continue
        doc_id = revs[0]["doc_id"]
        if idx < len(pages) - 1:
            snapshots["t0"].append(revs[0])
            snapshots["t1"].append(revs[1])
            events.append({"transition": "t0->t1", "op": "MODIFY", "doc_id": doc_id})
            if idx == 0:
                events.append({"transition": "t1->t2", "op": "DELETE", "doc_id": doc_id})
            else:
                snapshots["t2"].append(revs[2])
                events.append({"transition": "t1->t2", "op": "MODIFY", "doc_id": doc_id})
        else:
            snapshots["t1"].append(revs[1])
            snapshots["t2"].append(revs[2])
            events.append({"transition": "t0->t1", "op": "ADD", "doc_id": doc_id})
            events.append({"transition": "t1->t2", "op": "MODIFY", "doc_id": doc_id})

    out_dir.mkdir(parents=True, exist_ok=True)
    for ver, docs in snapshots.items():
        (out_dir / f"{ver}.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")
    (out_dir / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")


def build_from_local(local_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["t0.json", "t1.json", "t2.json", "events.json"]:
        src = local_dir / name
        if src.exists():
            (out_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", nargs="+", default=DEFAULT_PAGES)
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/revision_stream"))
    args = parser.parse_args()

    if args.local_dir is not None:
        build_from_local(args.local_dir, args.out_dir)
    else:
        build_from_wikipedia(args.pages, args.out_dir)


if __name__ == "__main__":
    main()
