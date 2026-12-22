from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time
import requests
import yaml

VALID_PHASES = {"index", "update", "query", "judge"}
OLLAMA_URL = "http://localhost:11434/api/generate"


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class UnifiedLLMClient:
    def __init__(self, config_path: str | Path = "configs/default.yaml", backend: str | None = None):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        self.backend = backend or config.get("backend", "ollama")
        self.ollama_model = config.get("ollama_model", config.get("model_name", "hf.co/Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"))
        self._totals: dict[tuple[str, str, str], dict[str, float | int]] = defaultdict(
            lambda: {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0, "calls": 0}
        )

    def generate(self, prompt: str, method: str, phase: str, doc_version: str = "t0") -> LLMResponse:
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase '{phase}'. Must be one of {sorted(VALID_PHASES)}.")

        if self.backend == "ollama":
            response = self._call_ollama(prompt)
        elif self.backend == "mock":
            response = self._call_mock(prompt, phase)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        bucket = self._totals[(method, phase, doc_version)]
        bucket["input_tokens"] += response.input_tokens
        bucket["output_tokens"] += response.output_tokens
        bucket["latency_ms"] += response.latency_ms
        bucket["calls"] += 1
        return response

    def _call_ollama(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        res = requests.post(
            OLLAMA_URL,
            json={"model": self.ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        res.raise_for_status()
        data = res.json()
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = data.get("response", "")
        input_tokens = data.get("prompt_eval_count")
        if input_tokens is None:
            input_tokens = len(prompt.split())
        output_tokens = data.get("eval_count")
        if output_tokens is None:
            output_tokens = len(text.split())
        return LLMResponse(
            text=text,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            latency_ms=latency_ms,
        )

    def _call_mock(self, prompt: str, phase: str) -> LLMResponse:
        start = time.perf_counter()
        lower = prompt.lower()
        if phase in {"index", "update"} or "extract" in lower or "json" in lower:
            text = json.dumps(
                {
                    "entities": [{"name": "EntityA", "type": "Concept"}],
                    "relations": [{"source": "EntityA", "relation": "relates_to", "target": "EntityB"}],
                }
            )
        elif phase == "judge":
            text = "1"
        else:
            text = "Mock answer based on retrieved context."
        latency_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            latency_ms=latency_ms,
        )

    def get_totals(self, method: str, phase: str | None = None) -> dict:
        totals = {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0, "calls": 0}
        for (m, p, _), bucket in self._totals.items():
            if m == method and (phase is None or p == phase):
                totals["input_tokens"] += bucket["input_tokens"]
                totals["output_tokens"] += bucket["output_tokens"]
                totals["latency_ms"] += bucket["latency_ms"]
                totals["calls"] += bucket["calls"]
        return totals

    def reset_totals(self) -> None:
        self._totals.clear()
