# rg3d-benchmark

Python 3.11 research repository for benchmarking RAG architectures over evolving document collections.

## Structure

- `configs/`: Configuration files (`default.yaml`)
- `data/raw/`: Raw document collections
- `data/processed/`: Processed datasets and chunks
- `src/llm/`: LLM backend interfaces
- `src/ingestion/`: Document ingestion and chunking pipelines
- `src/methods/`: RAG architecture implementations
- `src/eval/`: Evaluation metrics and benchmark runners
- `results/`: Benchmark output files
- `app/`: Application entrypoints
- `tests/`: Unit and integration tests

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
