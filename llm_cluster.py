"""
llm_cluster.py

Utility helpers for requesting the parameter clusters from an OpenAI model.
Falls back to the previously hard-coded clusters if any part of the API call
fails. Results are cached to disk so the expensive call is only made once unless
`force_refresh=True` is provided.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Mapping

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore


ClusterMapping = Dict[str, List[int]]


DEFAULT_CLUSTERS: ClusterMapping = {
    "A_demand_congestion": [0, 1, 2, 3],
    "B_capacity": [4, 5],
    "C_reliability_penalty": [6, 7],
    "D_imbalance_stability": [8, 9],
}

PROMPT = """You are an energy systems planning expert. We are optimizing 10 \
normalized parameters, p0..p9, and you must group the parameters into \
functionally coherent clusters. Every parameter must appear in exactly one \
cluster, the order of indices must be ascending within each cluster, and \
clusters must be returned as a JSON object where each key is a short name and \
each value is an array of parameter indices. Only respond with JSON.
"""


class ClusterRetrievalError(RuntimeError):
    """Raised when the LLM could not be queried and no fallback is allowed."""


def _client() -> OpenAI:
    if OpenAI is None:
        raise ClusterRetrievalError(
            "The `openai` package is required to fetch clusters from the API."
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise ClusterRetrievalError(
            "OPENAI_API_KEY must be set to fetch clusters from the API."
        )
    return OpenAI()


def _validate_clusters(payload: Mapping[str, object]) -> ClusterMapping:
    if not isinstance(payload, Mapping):
        raise ClusterRetrievalError("LLM response must be a JSON object.")

    parsed: ClusterMapping = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            raise ClusterRetrievalError("Cluster names must be strings.")
        if not isinstance(value, list) or not value:
            raise ClusterRetrievalError(
                f"Cluster '{key}' must be a non-empty list of indices."
            )
        try:
            parsed[key] = [int(v) for v in value]
        except (TypeError, ValueError) as exc:
            raise ClusterRetrievalError(
                f"Cluster '{key}' indices must be integers."
            ) from exc
    return parsed


def _parse_clusters(raw_text: str) -> ClusterMapping:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ClusterRetrievalError(f"LLM response was not valid JSON: {exc}") from exc

    return _validate_clusters(payload)


def _call_openai(model: str, prompt: str) -> ClusterMapping:
    client = _client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You convert natural language descriptions into JSON clusters.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    content = response.choices[0].message.content
    if not content:
        raise ClusterRetrievalError("LLM response was empty.")
    return _parse_clusters(content)


def _default_cache_path() -> Path:
    return Path(__file__).with_suffix(".cache.json")


def get_clusters(
    *,
    model: str = "gpt-4o-mini",
    prompt: str = PROMPT,
    cache_path: Path | None = None,
    force_refresh: bool = False,
    fallback_to_default: bool = True,
) -> ClusterMapping:
    """
    Retrieve clusters via the OpenAI API, cache the JSON, and optionally fall
    back to DEFAULT_CLUSTERS. Intended to run once at import time.
    """
    cache_file = cache_path or _default_cache_path()

    if not force_refresh and cache_file.exists():
        try:
            with cache_file.open("r", encoding="utf-8") as fh:
                cached = json.load(fh)
            return _validate_clusters(cached)
        except OSError:
            pass
        except ClusterRetrievalError:
            pass

    try:
        clusters = _call_openai(model, prompt)
    except ClusterRetrievalError:
        if fallback_to_default:
            clusters = DEFAULT_CLUSTERS
        else:
            raise
    else:
        try:
            cache_file.write_text(json.dumps(clusters, indent=2), encoding="utf-8")
        except OSError:
            # Cache failures should not block downstream execution
            pass

    return clusters


if __name__ == "__main__":
    clusters = get_clusters()
    print(json.dumps(clusters, indent=2))
