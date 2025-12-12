"""
llm_cluster.py

Instead of using an LLM, we derive parameter "clusters" directly
from the symbolic computation tree.

For each node in the AST, we compute the set of parameter indices (var nodes)
that appear in its subtree, including itself if it's a var node.

We output a JSON object mapping a node identifier (e.g. "root",
"root.left", "root.left.right", etc.) to a list of parameter indices.

Example output:

{
  "root": [1, 4, 7],
  "root.left": [1, 4],
  "root.left.left": [1],
  "root.right": [7],
  ...
}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any, Set

ClusterMapping = Dict[str, List[int]]
DEFAULT_NUM_PARAMS = 8


# ---------------------------------------------------------------------------
# Helpers to load the tree JSON
# ---------------------------------------------------------------------------

def _tree_path(num_params: int) -> Path:
    """
    Default location for the computation tree JSON.
    Filename convention: computation_tree_<num_params>.json
    """
    return Path(__file__).resolve().with_name(f"computation_tree_{num_params}.json")


def _load_tree(num_params: int, path: Path | None = None) -> Dict[str, Any]:
    """
    Load the nested AST tree JSON for a given num_params.
    """
    if path is None:
        path = _tree_path(num_params)
    if not path.exists():
        raise FileNotFoundError(
            f"Computation tree JSON not found at {path}. "
            f"Expected a file named computation_tree_{num_params}.json."
        )
    with path.open("r", encoding="utf-8") as f:
        tree = json.load(f)
    # Basic sanity check
    if tree.get("num_params") != num_params:
        raise ValueError(
            f"Tree file {path} reports num_params={tree.get('num_params')}, "
            f"but {num_params} was requested."
        )
    if "root" not in tree:
        raise ValueError(f"Tree file {path} does not contain a 'root' node.")
    return tree


# ---------------------------------------------------------------------------
# Traverse AST and compute param sets per node
# ---------------------------------------------------------------------------

def _collect_params_per_node(
    node: Dict[str, Any],
    node_id: str,
    out: Dict[str, List[int]],
) -> Set[int]:
    """
    Recursively compute the set of parameter indices used in the subtree
    rooted at `node`, and store it in `out[node_id]` as a sorted list.

    Node format:

      - Variable leaf:
        { "node_type": "var", "index": <int> }

      - Constant leaf:
        { "node_type": "const", "value": <float> }

      - Op node:
        {
          "node_type": "op",
          "op": "add" | "sub" | "mul" | "mod",
          "left":  <node>,
          "right": <node>
        }
    """
    node_type = node.get("node_type")

    if node_type == "var":
        idx = int(node["index"])
        params_here = {idx}

    elif node_type == "const":
        params_here = set()

    elif node_type == "op":
        # Recurse on children with extended node_id paths
        left_params = _collect_params_per_node(node["left"], f"{node_id}.left", out)
        right_params = _collect_params_per_node(node["right"], f"{node_id}.right", out)
        params_here = left_params | right_params

    else:
        raise ValueError(f"Unknown node_type: {node_type}")

    # Store sorted list for this node
    out[node_id] = sorted(params_here)
    return params_here


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_clusters(
    *,
    num_params: int = DEFAULT_NUM_PARAMS,
    tree_path: Path | None = None,
) -> ClusterMapping:
    """
    Derive per-node parameter lists directly from the computation tree JSON.

    For each node in the AST, we compute which parameter indices (0..num_params-1)
    appear in its subtree. The result is a mapping:

        node_id (str) -> sorted list of parameter indices

    Node IDs are strings of the form:
        "root"
        "root.left"
        "root.right"
        "root.left.left"
        ...

    Note:
      - This is *not* clustering in the graph-theoretic sense; it's a
        per-node dependency summary.
      - Parameters that never appear in the tree will simply not appear
        in any of the lists (they do still exist as params; the tree just
        doesn't depend on them).
    """
    tree = _load_tree(num_params, path=tree_path)
    root = tree["root"]

    out: ClusterMapping = {}
    _collect_params_per_node(root, "root", out)
    return out


# ---------------------------------------------------------------------------
# CLI / debug usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Main block intentionally left empty to avoid side effects on import.
    pass
