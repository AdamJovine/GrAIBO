"""
llm_prior.py

Builds a structural prior network for the toy computation tree. By default we
ask an LLM to read the generated Python evaluator for the tree, trace it
line-by-line, and classify how increasing each parameter affects the output:
high/low increase, neutral/uncertain, low/high decrease. These labels become
direction-aware prior weights (and sign/monotonicity descriptors). If you
disable the LLM path (prefer_llm=False), we fall back to a deterministic
structural heuristic over the JSON AST files.

We then construct a simple three-layer graph:

  params:        p0, p1, ..., p_{n-1}
  intermediates: ["score"]        (the tree output)
  objectives:    ["utility"]      (or provided objective_names)

Edges:
  - p_i -> "score" with probability in [0, 1], from LLM (preferred) or tree
    heuristic (only if LLM is disabled).
  - "score" -> each objective with probability 1.0.

This gives downstream BO code a soft prior over which parameters are more
likely to matter for the objective.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Set
import os
import re
import textwrap

from env_utils import load_env_file

load_env_file()  # ensure OPENAI_API_KEY from local .env is available
from openai import OpenAI  # type: ignore
import openai  # type: ignore


# ---------------------------------------------------------------------------
# Basic types and constants
# ---------------------------------------------------------------------------
DEFAULT_NUM_PARAMS = 100
DEFAULT_PARAM_NAMES = [f"p{i}" for i in range(DEFAULT_NUM_PARAMS)]
DEFAULT_INTERMEDIATE_NAMES = ["score"]
DEFAULT_OBJECTIVE_NAMES = ["utility"]
DEFAULT_LLM_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# Predefined computation trees (num_params -> path)
_COMPUTATION_TREE_PATHS: Dict[int, Path] = {
    8: Path(__file__).resolve().parent / "computation_tree_8.json",
    36: Path(__file__).resolve().parent / "computation_tree_36.json",
    64: Path(__file__).resolve().parent / "computation_tree_64.json",
    128: Path(__file__).resolve().parent / "computation_tree_128.json",
}
COMPUTATION_CODE_BASENAME = "computation_tree_{n}_code.py"

MONOTONICITY_VALUES = {"increasing", "decreasing", "non_monotonic", "unknown"}
SIGN_VALUES = {"positive", "negative", "mixed", "unknown"}

EFFECT_LABELS = {
    "high_increase": {"weight": 1.0, "sign": "positive", "monotonicity": "increasing"},
    "low_increase": {"weight": 0.6, "sign": "positive", "monotonicity": "increasing"},
    "neutral_or_uncertain": {"weight": 0.1, "sign": "unknown", "monotonicity": "unknown"},
    "low_decrease": {"weight": 0.6, "sign": "negative", "monotonicity": "decreasing"},
    "high_decrease": {"weight": 1.0, "sign": "negative", "monotonicity": "decreasing"},
}
VALID_EFFECT_LABELS = set(EFFECT_LABELS.keys())


@dataclass
class InfluenceEdge:
    """Directed edge with prior probability and qualitative descriptors."""

    source: str
    target: str
    probability: float
    monotonicity: str = "unknown"
    sign: str = "unknown"
    rationale: str | None = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "target": self.target,
            "probability": self.probability,
            "monotonicity": self.monotonicity,
            "sign": self.sign,
            "rationale": self.rationale,
        }


@dataclass
class ParamEffect:
    """LLM-assessed effect of increasing a parameter on the output."""

    name: str
    label: str
    weight: float
    sign: str
    monotonicity: str
    rationale: str | None = None


@dataclass
class PriorNetwork:
    """Structural prior encoded as a three-layer graph."""

    params: List[str]
    intermediates: List[str]
    objectives: List[str]
    edges: List[InfluenceEdge]

    def node_groups(self) -> Dict[str, List[str]]:
        return {
            "params": list(self.params),
            "intermediates": list(self.intermediates),
            "objectives": list(self.objectives),
        }

    def probability_lookup(self) -> Dict[Tuple[str, str], float]:
        lookup: Dict[Tuple[str, str], float] = {}
        for edge in self.edges:
            lookup[(edge.source, edge.target)] = edge.probability
        return lookup

    def find_edge(self, source: str, target: str) -> InfluenceEdge | None:
        for edge in self.edges:
            if edge.source == source and edge.target == target:
                return edge
        return None

    def param_to_intermediate_matrix(self) -> Dict[str, List[float]]:
        """Maps each intermediate to probabilities for all params."""
        matrix = {h: [0.0 for _ in self.params] for h in self.intermediates}
        index = {p: i for i, p in enumerate(self.params)}
        for edge in self.edges:
            if edge.source in index and edge.target in matrix:
                matrix[edge.target][index[edge.source]] = edge.probability
        return matrix

    def intermediate_to_objective_matrix(self) -> Dict[str, List[float]]:
        """Maps each objective to probabilities for all intermediates."""
        matrix = {y: [0.0 for _ in self.intermediates] for y in self.objectives}
        index = {h: i for i, h in enumerate(self.intermediates)}
        for edge in self.edges:
            if edge.source in index and edge.target in matrix:
                matrix[edge.target][index[edge.source]] = edge.probability
        return matrix


# ---------------------------------------------------------------------------
# LLM-based importance from Python code
# ---------------------------------------------------------------------------

def _code_path(num_params: int) -> Path:
    """Default location for the auto-generated Python evaluator."""
    return Path(__file__).resolve().parent / COMPUTATION_CODE_BASENAME.format(n=num_params)


def _build_llm_effect_prompt(param_names: Sequence[str], code_text: str) -> str:
    """Prompt that asks the LLM to classify directional effects per parameter."""
    param_listing = ", ".join(f"{i}:{name}" for i, name in enumerate(param_names))
    options = ", ".join(sorted(VALID_EFFECT_LABELS))
    return textwrap.dedent(
        f"""
        Read the Python function evaluate(params) and classify how increasing each
        input changes the returned score. Work line-by-line to trace data flow.

        The params list has {len(param_names)} entries in order: {param_listing}.
        Assume other params stay near 0.5 while one parameter increases slightly.

        For each parameter, choose exactly one label:
          - high_increase   : clear, strong positive effect on the final return
          - low_increase    : mild positive effect
          - neutral_or_uncertain : no noticeable effect OR hard to predict/mixed
          - low_decrease    : mild negative effect
          - high_decrease   : clear, strong negative effect

        Respond with strict JSON only (no markdown fences). The array MUST have
        exactly {len(param_names)} items in the same param order. Provide a short
        rationale referencing the code path you used.

        Format:
        {{
          "effects": [
            {{"param": "p0", "effect": "high_increase", "rationale": "reason"}},
            ...
          ]
        }}

        Python code:
        ```
        {code_text}
        ```
        """
    ).strip()


def _rhs_symbols_from_expr(expr: str) -> List[str]:
    """Extract RHS symbols (p#/t#) in order, deduplicated."""
    seen = {}
    for m in re.finditer(r"\b([pt]\d+)\b", expr):
        tok = m.group(1)
        if tok not in seen:
            seen[tok] = None
    return list(seen.keys())


def _build_llm_single_edge_prompt(edge_line: str, symbols: Sequence[str]) -> str:
    """Prompt asking for a single edge effect label."""
    sym_list = ", ".join(symbols) if symbols else "none"
    return textwrap.dedent(
        f"""
        Label each RHS value for this edge with:
          - importance: high or low
          - direction: increase or decrease (effect on the left-hand result if that value increases)

        Respond with strict JSON only (no markdown). Use exactly these values.
        Format example:
        {{
          "effects": [
            {{"param": "p0", "importance": "high", "direction": "increase"}},
            ...
          ]
        }}

        Values: {sym_list}

        Edge:
        {edge_line}
        """
    ).strip()


def _default_tree_path(num_params: int) -> Path | None:
    """Best-effort lookup for the computation tree JSON path."""
    if num_params in _COMPUTATION_TREE_PATHS:
        return _COMPUTATION_TREE_PATHS[num_params]
    return None


def _node_to_expr(node: Dict[str, Any]) -> str:
    """Render a tree node to a compact infix string."""
    ntype = node.get("node_type")
    if ntype == "var":
        return f"p{int(node['index'])}"
    if ntype == "const":
        return str(node.get("value", 0.0))
    if ntype == "op":
        op = node.get("op", "?")
        left = _node_to_expr(node["left"])
        right = _node_to_expr(node["right"])
        sym = { "add": "+", "sub": "-", "mul": "*", "mod": "%" }.get(op, op)
        return f"({left} {sym} {right})"
    return "?"


def _enumerate_ops_with_params(
    node: Dict[str, Any],
    ops: List[Tuple[str, str, List[int]]],
    names: List[str],
) -> Tuple[str, Set[int]]:
    """Post-order traversal assigning temp names t0, t1, ... to op nodes."""
    ntype = node.get("node_type")
    if ntype == "var":
        idx = int(node["index"])
        return f"p{idx}", {idx}
    if ntype == "const":
        return str(node.get("value", 0.0)), set()
    if ntype != "op":
        return "?", set()

    left_name, left_params = _enumerate_ops_with_params(node["left"], ops, names)
    right_name, right_params = _enumerate_ops_with_params(node["right"], ops, names)
    name = f"t{len(ops)}"
    names.append(name)
    op = node.get("op", "?")
    sym = {"add": "+", "sub": "-", "mul": "*", "mod": "%"}.get(op, op)
    expr = f"{left_name} {sym} {right_name}"
    params = sorted(left_params | right_params)
    ops.append((name, expr, params))
    return name, set(params)


def _edge_lines_from_tree(tree: Dict[str, Any]) -> Tuple[List[str], Dict[str, List[int]], List[str]]:
    """Return edge expressions and param membership per edge from the computation tree."""
    ops: List[Tuple[str, str, List[int]]] = []
    names: List[str] = []
    root = tree.get("root")
    if isinstance(root, dict):
        _enumerate_ops_with_params(root, ops, names)
    edge_lines: List[str] = []
    params_per_edge: Dict[str, List[int]] = {}
    edge_ids: List[str] = []
    for name, expr, params in ops:
        params_per_edge[name] = params
        edge_lines.append(f"{name} = {expr}")
        edge_ids.append(name)
    return edge_lines, params_per_edge, edge_ids


def _summarize_edge_weights(
    edge_weights: Sequence[Mapping[int, float]],
    edge_lines: Sequence[str],
    edge_ids: Sequence[str],
) -> str:
    """Build a human-readable summary of edge weights alongside their expressions."""
    rows = []
    for w, line, edge_id in zip(edge_weights, edge_lines, edge_ids):
        vals = [f"p{idx}:{wt:+.2f}" for idx, wt in w.items()]
        joined = ", ".join(vals) if vals else "no params"
        rows.append(f"{edge_id}: {line}    weights: {joined}")
    return "\n".join(rows)


def _extract_relevant_code(
    code_text: str,
    param_names: Sequence[str],
    tree: Dict[str, Any] | None = None,
) -> str:
    """
    Build a concise snippet for the LLM, using the computation tree if available.

    If a tree is provided, we render edge-level expressions; otherwise we fall
    back to the raw code.
    """
    if tree is not None:
        edge_lines, _, _ = _edge_lines_from_tree(tree)
        if edge_lines:
            return "\n".join(edge_lines)
    # Fallback: original code
    return code_text


def _normalize_effect_label(label: str) -> str:
    """Map arbitrary LLM strings to canonical effect labels."""
    normalized = re.sub(r"[^a-z]+", "_", label.lower()).strip("_")
    synonyms = {
        "high_increase": "high_increase",
        "strong_increase": "high_increase",
        "strong_positive": "high_increase",
        "large_increase": "high_increase",
        "big_increase": "high_increase",
        "low_increase": "low_increase",
        "small_increase": "low_increase",
        "mild_increase": "low_increase",
        "slight_increase": "low_increase",
        "neutral": "neutral_or_uncertain",
        "no_effect": "neutral_or_uncertain",
        "none": "neutral_or_uncertain",
        "hard_to_predict": "neutral_or_uncertain",
        "uncertain": "neutral_or_uncertain",
        "unknown": "neutral_or_uncertain",
        "mixed": "neutral_or_uncertain",
        "low_decrease": "low_decrease",
        "small_decrease": "low_decrease",
        "mild_decrease": "low_decrease",
        "slight_decrease": "low_decrease",
        "high_decrease": "high_decrease",
        "strong_decrease": "high_decrease",
        "strong_negative": "high_decrease",
        "large_decrease": "high_decrease",
    }
    canonical = synonyms.get(normalized, normalized)
    if canonical in VALID_EFFECT_LABELS:
        return canonical
    return "neutral_or_uncertain"


def _with_effect_length_warning(prompt: str, expected: int, received: int) -> str:
    """Prepend corrective instruction when effect list has wrong length."""
    warning = textwrap.dedent(
        f"""
        You previously returned {received} items, but exactly {expected} are required.
        Reply again with valid JSON only (no markdown fences) and ensure the 'effects'
        array has {expected} entries in param order. If unsure, repeat or pad entries
        with neutral_or_uncertain.
        """
    ).strip()
    return f"{warning}\n\n{prompt}"


def _strip_json_fence(text: str) -> str:
    """Remove ```json fences if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        lines = stripped.splitlines()
        if lines and lines[0].strip().lower().startswith("json"):
            lines = lines[1:]
        stripped = "\n".join(lines)
    return stripped.strip()


def _extract_json_payload(text: str) -> Any:
    """
    Try to pull a JSON payload out of an LLM response (with light cleanup).
    """
    cleaned = _strip_json_fence(text)
    return json.loads(cleaned)


class EffectLengthError(ValueError):
    """Raised when the LLM returns the wrong number of effect labels."""

    def __init__(self, expected: int, received: int) -> None:
        super().__init__(f"Expected {expected} effects, got {received}.")
        self.expected = expected
        self.received = received


def _coerce_effects(raw: Any, param_names: Sequence[str]) -> List[ParamEffect]:
    """Parse and normalize effect labels from an LLM response."""
    data = raw
    if isinstance(raw, dict):
        for key in ("effects", "assessments", "parameters", "params", "items"):
            if isinstance(raw.get(key), list):
                data = raw[key]
                break
        else:
            data = next((v for v in raw.values() if isinstance(v, list)), None)

    if not isinstance(data, list):
        return [ParamEffect(name=str(p), label="neutral_or_uncertain", weight=0.0, sign="unknown", monotonicity="unknown") for p in param_names]

    effects: List[ParamEffect] = []
    for i, pname in enumerate(param_names):
        entry = data[i] if i < len(data) else {}
        label: str = "neutral_or_uncertain"
        rationale: str | None = None

        if isinstance(entry, dict):
            label = str(
                entry.get("effect")
                or entry.get("label")
                or entry.get("direction")
                or entry.get("impact")
                or "neutral_or_uncertain"
            )
            rationale = entry.get("rationale") or entry.get("why") or entry.get("explanation")
            if rationale is not None:
                rationale = str(rationale)
        elif isinstance(entry, str):
            label = entry
        elif isinstance(entry, (list, tuple)) and entry:
            label = str(entry[0])

        canonical = _normalize_effect_label(label)
        meta = EFFECT_LABELS.get(canonical, EFFECT_LABELS["neutral_or_uncertain"])
        effects.append(
            ParamEffect(
                name=str(pname),
                label=canonical,
                weight=float(meta["weight"]),
                sign=str(meta["sign"]),
                monotonicity=str(meta["monotonicity"]),
                rationale=rationale,
            )
        )

    max_weight = max((e.weight for e in effects), default=0.0)
    if max_weight > 0:
        for e in effects:
            e.weight = e.weight / max_weight
    return effects


def _coerce_single_edge_effect(
    raw: Any,
    edge_name: str,
    params_per_edge: Mapping[str, Sequence[int]],
) -> Dict[int, float]:
    """
    Parse a single edge response into param -> signed weight, expanding t# to its params.

    Mapping:
      high + increase   ->  +0.9
      high + decrease   ->  -0.9
      low  + increase   ->  +0.6
      low  + decrease   ->  -0.6
      otherwise         ->   0.0
    """
    data = raw
    if isinstance(raw, dict):
        if isinstance(raw.get("effects"), list):
            data = raw["effects"]
        else:
            data = next((v for v in raw.values() if isinstance(v, list)), None)
    expected_params = params_per_edge.get(edge_name, [])
    print(f"DEBUG _coerce_single_edge_effect start raw={raw} edge_name={edge_name} expected_params={expected_params} params_per_edge={params_per_edge}", flush=True)
    def _weight(importance: str, direction: str) -> float:
        importance = importance.lower()
        direction = direction.lower()
        if importance == "high" and direction == "increase":
            return 0.9
        if importance == "high" and direction == "decrease":
            return -0.9
        if importance == "low" and direction == "increase":
            return 0.6
        if importance == "low" and direction == "decrease":
            return -0.6
        return 0.0

    weights: Dict[int, float] = {idx: 0.0 for idx in expected_params}
    for item in data:
        param = str(item.get("param") or item.get("name") or "").strip()

        importance = str(item.get("importance") or "").strip()
        direction = str(item.get("direction") or "").strip()
        w = _weight(importance, direction)
        print(f"DEBUG edge={edge_name} item={item} param_field={param} importance={importance} direction={direction} weight={w}", flush=True)
        # If p# or bare digits
        m_p = re.match("p?(\\d+)$", param)
        if m_p:
            idx = int(m_p.group(1))
            weights[idx] = w
        # If t# -> expand to params of that temp
        m_t = re.match("t(\\d+)$", param.lower())
        if m_t:
            tname = f"t{m_t.group(1)}"
            for idx in params_per_edge.get(tname, []):
                weights[idx] = w
            continue

    print(f"DEBUG _coerce_single_edge_effect end edge={edge_name} weights={weights}", flush=True)
    return weights


def _map_edge_labels_to_params(
    edge_weights: Sequence[Mapping[int, float]],
    params_per_edge: Mapping[str, Sequence[int]],
    param_names: Sequence[str],
) -> List[ParamEffect]:
    """Propagate edge-level signed weights to parameter effects by product accumulation."""
    num_params = len(param_names)
    accum = [1.0 for _ in range(num_params)]
    seen = [False for _ in range(num_params)]

    for edge_w, (_edge_id, params) in zip(edge_weights, params_per_edge.items()):
        for idx in params:
            if idx >= num_params:
                continue
            seen[idx] = True
            w = float(edge_w.get(idx, 0.0))
            if w == 0.0:
                continue
            accum[idx] *= w

    max_abs = max((abs(accum[i]) for i in range(num_params) if seen[i]), default=0.0)
    effects: List[ParamEffect] = []
    for i, name in enumerate(param_names):
        val = accum[i] if seen[i] else 0.0
        weight = abs(val)
        sign = "positive" if val > 0 else "negative" if val < 0 else "unknown"
        monotonicity = "increasing" if val > 0 else "decreasing" if val < 0 else "unknown"
        label = "high_increase" if weight >= 0.8 else "low_increase"
        if val < 0:
            label = "high_decrease" if weight >= 0.8 else "low_decrease"
        effects.append(
            ParamEffect(
                name=str(name),
                label=label,
                weight=float(weight),
                sign=sign,
                monotonicity=monotonicity,
                rationale="Product of edge weights involving this parameter.",
            )
        )

    if max_abs > 0:
        for e in effects:
            e.weight = e.weight / max_abs
    return effects


def _align_effects(effects: Sequence[ParamEffect], param_names: Sequence[str]) -> List[ParamEffect]:
    """Align effect list to param order, filling missing entries as neutral."""
    by_name = {e.name: e for e in effects}
    aligned: List[ParamEffect] = []
    fallback_meta = EFFECT_LABELS["neutral_or_uncertain"]

    for i, pname in enumerate(param_names):
        effect = by_name.get(pname)
        if effect is None and i < len(effects):
            effect = effects[i]
        if effect is None:
            effect = ParamEffect(
                name=str(pname),
                label="neutral_or_uncertain",
                weight=float(fallback_meta["weight"]),
                sign=str(fallback_meta["sign"]),
                monotonicity=str(fallback_meta["monotonicity"]),
                rationale="Filled to match param list.",
            )
        aligned.append(effect)

    max_weight = max((e.weight for e in aligned), default=0.0)
    if max_weight > 0:
        for e in aligned:
            e.weight = e.weight / max_weight
    return aligned


def _call_llm_chat(prompt: str, model: str) -> str:
    """Call OpenAI chat API using either new or legacy client."""
    print('PROMPT ' , prompt)
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def _effects_from_llm_code(
    num_params: int,
    param_names: Sequence[str],
    code_path: Path | None = None,
    tree_path: Path | None = None,
    llm_model: str | None = None,
) -> List[ParamEffect]:
    """Ask an LLM to classify directional effects for each parameter (edge-driven)."""
    target = code_path or _code_path(num_params)
    code_text = target.read_text(encoding="utf-8")
    m = re.search(r"#\\s*num_params\\s*=\\s*(\\d+)", code_text)
    tree = None
    resolved_tree_path = tree_path or _default_tree_path(num_params)
    if resolved_tree_path and resolved_tree_path.exists():
        tree = _load_tree_from_path(resolved_tree_path)

    model = llm_model or DEFAULT_LLM_MODEL

    # Build edge list for prompting
    edge_lines: List[str] = []
    params_per_edge: Dict[str, List[int]] = {}
    edge_ids: List[str] = []
    if tree is not None:
        edge_lines, params_per_edge, edge_ids = _edge_lines_from_tree(tree)

    # If we have edges, prompt per-edge; else fallback to param-level prompt
    print('Using edge-wise prompting' if edge_lines else 'Using param-level prompting')
    if edge_lines:
        edge_weights: List[Dict[int, float]] = []
        for edge_line, edge_name in zip(edge_lines, edge_ids):
            rhs_part = edge_line.split("=", 1)[1] if "=" in edge_line else edge_line
            rhs_symbols = _rhs_symbols_from_expr(rhs_part)
            symbols = rhs_symbols or [edge_name] + [f"p{idx}" for idx in params_per_edge.get(edge_name, [])]
            prompt = _build_llm_single_edge_prompt(edge_line, symbols)
            print('PROMPT ', prompt, flush=True)
            raw = _call_llm_chat(prompt, model=model)
            if not raw or not raw.strip():
                return []
            payload = _extract_json_payload(raw)
            print('payload' , payload)
            w = _coerce_single_edge_effect(payload, edge_name, params_per_edge)
            edge_weights.append(w)
            print("EDGE WEIGHTS " , edge_weights)
                
 

        if len(edge_weights) == len(edge_lines):
            print("\nEdge weight summary:\n" + _summarize_edge_weights(edge_weights, edge_lines, edge_ids))
            return _map_edge_labels_to_params(
                edge_weights,
                params_per_edge,
                param_names,
            )

    # Fallback: param-level prompt if no edges or edge prompting failed
    code_snippet = _extract_relevant_code(code_text, param_names, tree=tree)
    prompt = _build_llm_effect_prompt(param_names, code_snippet)
    print('PROMPT ', prompt, flush=True)
    raw = _call_llm_chat(prompt, model=model)
    if not raw or not raw.strip():
        return []
    print("RAW RESPONSE (param-level):", raw, flush=True)
    payload = _extract_json_payload(raw)
    return _coerce_effects(payload, param_names)


# ---------------------------------------------------------------------------
# Tree loading and structural importance calculation
# ---------------------------------------------------------------------------

def _load_tree_from_path(path: Path) -> Dict[str, Any]:
    """
    Load a computation tree JSON file (nested AST).

    Expected format:
    {
      "num_params": <int>,
      "root": {...}
    }
    """
    with path.open("r", encoding="utf-8") as f:
        tree = json.load(f)
    return tree


def _accumulate_param_scores(
    node: Dict[str, Any],
    depth: int,
    scores: List[float],
    base: float = 2.0,
) -> None:
    """
    Recursively walk the AST and accumulate a structural importance score
    for each parameter index.

    Heuristic:
      - For a var leaf with index i at depth d, add base^(-d) to scores[i].
      - const leaves contribute nothing.
      - op nodes just recurse into children.

    This makes parameters used closer to the root (small d) contribute more.
    """
    node_type = node.get("node_type")
    if node_type == "var":
        idx = int(node["index"])
        # Depth 0 => weight 1.0, depth 1 => 0.5, depth 2 => 0.25, ...
        weight = base ** (-depth)
        scores[idx] += weight
        return

    if node_type == "const":
        return

    if node_type == "op":
        _accumulate_param_scores(node["left"], depth + 1, scores, base=base)
        _accumulate_param_scores(node["right"], depth + 1, scores, base=base)
        return

    return


def _importance_from_tree(tree: Dict[str, Any]) -> List[float]:
    """Compute normalized importance scores for one tree."""
    num_params = int(tree["num_params"])
    root = tree["root"]

    scores = [0.0 for _ in range(num_params)]
    _accumulate_param_scores(root, depth=0, scores=scores, base=2.0)

    max_score = max(scores) if scores else 0.0
    if max_score <= 0.0:
        return [1.0 for _ in range(num_params)]
    return [s / max_score for s in scores]


def _align_scores(scores: List[float], target_len: int) -> List[float]:
    """Trim or pad scores to match target_len."""
    aligned = [0.0 for _ in range(target_len)]
    limit = min(target_len, len(scores))
    aligned[:limit] = scores[:limit]
    return aligned


def _compute_param_importance(
    num_params: int,
    tree_paths: Mapping[int, Path] | None = None,
) -> List[float]:
    """
    Aggregate structural importance across available computation trees.

    We load all known tree files (8, 36, 64, 128 params by default), align
    their per-parameter importance vectors to the requested num_params, and
    average them with a simple distance-based weight (closer sizes get more
    influence).
    """
    if tree_paths is None:
        tree_paths = _COMPUTATION_TREE_PATHS

    aggregated = [0.0 for _ in range(num_params)]
    total_weight = 0.0

    for tree_num, path in tree_paths.items():
        tree = _load_tree_from_path(path)

        raw_scores = _importance_from_tree(tree)
        aligned = _align_scores(raw_scores, num_params)

        # Weight favors trees whose dimension is closer to the requested num_params.
        tree_dim = int(tree.get("num_params", tree_num))
        weight = 1.0 / (1.0 + abs(num_params - tree_dim))
        for i in range(num_params):
            aggregated[i] += weight * aligned[i]
        total_weight += weight

    if total_weight <= 0.0:
        # No trees available; fall back to uniform prior.
        return [1.0 for _ in range(num_params)]

    averaged = [val / total_weight for val in aggregated]
    max_val = max(averaged) if averaged else 0.0
    if max_val <= 0.0:
        return [1.0 for _ in range(num_params)]
    return [val / max_val for val in averaged]


# ---------------------------------------------------------------------------
# Build prior network from tree (no LLM)
# ---------------------------------------------------------------------------

def build_prior_network(
    *,
    param_names: Sequence[str] = DEFAULT_PARAM_NAMES,
    intermediate_names: Sequence[str] | None = None,
    objective_names: Sequence[str] = DEFAULT_OBJECTIVE_NAMES,
    tree_path: Path | None = None,
    tree_paths: Mapping[int, Path] | None = None,
    code_path: Path | None = None,
    llm_model: str | None = None,
    prefer_llm: bool = True,
    context_paths: Sequence[Path] | None = None,  # accepted for compatibility
) -> PriorNetwork:
    """
    Build a structural prior network using an LLM (preferred) or tree heuristic.

    - param_names: names for parameters, e.g. ["p0", "p1", ...].
        The length of this list determines num_params.
    - intermediate_names: if provided, we use the first one as the "score"
        node; otherwise we default to ["score"].
    - objective_names: objective node names (defaults to ["utility"]).
    - code_path: optional override for the generated Python evaluator
        (computation_tree_<n>_code.py). If None, defaults based on num_params.
    - llm_model: optional override of the OpenAI model name. Defaults to
        env OPENAI_MODEL or "gpt-4o-mini".
    - prefer_llm: if True (default), attempt to ask the LLM for per-parameter
        probabilities; errors are propagated (no fallback). Set to False to
        skip LLM and use the structural heuristic instead.
    - tree_path: optional override for a single tree JSON to use for fallback
        instead of the pre-defined set; its num_params must match len(param_names).
    - tree_paths: optional mapping of {num_params: Path} to override the
        default set of computation trees we aggregate over for fallback.
    - context_paths: accepted for compatibility with callers; currently unused.

    The resulting network has:
      params        = param_names
      intermediates = [score_name]
      objectives    = objective_names

    Edges:
      - param[i] -> score_name with probability = importance[i] in [0,1].
      - score_name -> objective for each objective with probability 1.0.
    """
    num_params = len(param_names)

    if prefer_llm:
        effects: List[ParamEffect] = _effects_from_llm_code(
            num_params=num_params,
            param_names=param_names,
            code_path=code_path,
            tree_path=tree_path,
            llm_model=llm_model,
        )
    else:
        # Explicit no-LLM path: structural heuristic over tree JSON files.
        paths = tree_paths
        if tree_path is not None:
            paths = {num_params: tree_path}
        heuristic_scores = _compute_param_importance(
            num_params=num_params,
            tree_paths=paths,
        )
        effects = [
            ParamEffect(
                name=str(p),
                label="neutral_or_uncertain",
                weight=float(heuristic_scores[i]),
                sign="unknown",
                monotonicity="unknown",
                rationale="Structural heuristic importance (LLM disabled).",
            )
            for i, p in enumerate(param_names)
        ]

    effects = _align_effects(effects, param_names)
    importance = [e.weight for e in effects]

    # Decide on intermediate (score) node name
    if intermediate_names is None or len(intermediate_names) == 0:
        inter_names = ["score"]
    else:
        inter_names = list(intermediate_names)
    score_name = inter_names[0]

    # Build edges: params -> score
    edges: List[InfluenceEdge] = []
    for p_name, imp, effect in zip(param_names, importance, effects):
        monotonicity = effect.monotonicity if effect.monotonicity in MONOTONICITY_VALUES else "unknown"
        sign = effect.sign if effect.sign in SIGN_VALUES else "unknown"
        rationale = effect.rationale or f"LLM assessment: {effect.label}"
        edges.append(
            InfluenceEdge(
                source=p_name,
                target=score_name,
                probability=float(imp),
                monotonicity=monotonicity,
                sign=sign,
                rationale=rationale,
            )
        )

    # Build edges: score -> objectives (assume strong link)
    for obj_name in objective_names:
        edges.append(
            InfluenceEdge(
                source=score_name,
                target=obj_name,
                probability=1.0,
                monotonicity="unknown",
                sign="unknown",
                rationale="Objective derived from the final score.",
            )
        )

    network = PriorNetwork(
        params=list(param_names),
        intermediates=inter_names,
        objectives=list(objective_names),
        edges=edges,
    )
    return network


# ---------------------------------------------------------------------------
# Save / load prior network
# ---------------------------------------------------------------------------

def save_prior(
    network: PriorNetwork,
    path: Path,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """
    Persist the prior network as JSON for future reproducibility.
    """
    payload: Dict[str, Any] = {
        "nodes": network.node_groups(),
        "edges": [edge.as_dict() for edge in network.edges],
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_prior(path: Path) -> PriorNetwork:
    """
    Load a previously saved prior network JSON file.
    """
    raw_text = path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    nodes = payload.get("nodes")
    params = [str(x) for x in nodes["params"]]
    intermediates = [str(x) for x in nodes["intermediates"]]
    objectives = [str(x) for x in nodes["objectives"]]

    raw_edges = payload.get("edges", [])

    edges: List[InfluenceEdge] = []
    for idx, item in enumerate(raw_edges):
        source = str(item.get("source"))
        target = str(item.get("target"))
        prob = float(item.get("probability", 0.0))
        monotonicity = str(item.get("monotonicity", "unknown")).lower()
        sign = str(item.get("sign", "unknown")).lower()
        rationale = item.get("rationale")
        if rationale is not None:
            rationale = str(rationale)
        edges.append(
            InfluenceEdge(
                source=source,
                target=target,
                probability=prob,
                monotonicity=monotonicity if monotonicity in MONOTONICITY_VALUES else "unknown",
                sign=sign if sign in SIGN_VALUES else "unknown",
                rationale=rationale,
            )
        )

    return PriorNetwork(
        params=params,
        intermediates=intermediates,
        objectives=objectives,
        edges=edges,
    )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def parameter_importance(
    network: PriorNetwork,
    score_name: str | None = None,
) -> List[float]:
    """
    Extract per-parameter importance from the network edges.

    We look at probabilities on edges param -> score_name (default: first
    intermediate). Returned list is length len(network.params) and normalized
    to a maximum of 1.0.
    """
    if not network.params:
        return []
    if score_name is None:
        if not network.intermediates:
            return [0.0 for _ in network.params]
        score_name = network.intermediates[0]
    matrix = network.param_to_intermediate_matrix()
    probs = matrix.get(score_name, [0.0 for _ in network.params])
    max_val = max(probs) if probs else 0.0
    if max_val > 0:
        probs = [p / max_val for p in probs]
    return probs
