from typing import Dict, Any, List
from pathlib import Path
import json
import math

import torch

SpecDict = Dict[str, Any]
_BASE_SEED = 12345
DEFAULT_NUM_PARAMS = 10  # fallback dimensionality for toy_sim and downstream pipelines


def _get_generator(num_params: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_BASE_SEED + 31817 * num_params)
    return gen


def _sample_op(gen: torch.Generator) -> str:
    ops = ["add", "sub", "mul", "mod"]
    idx = int(torch.randint(0, len(ops), (1,), generator=gen).item())
    return ops[idx]


def _sample_const(gen: torch.Generator) -> float:
    # Random constant in a reasonable range
    return float(torch.empty(1).uniform_(-2.0, 2.0, generator=gen).item())


def _sample_var_index(num_params: int, gen: torch.Generator) -> int:
    return int(torch.randint(0, num_params, (1,), generator=gen).item())


def _count_ops(node: Dict[str, Any]) -> int:
    """Count how many 'op' nodes are in the AST subtree rooted at `node`."""
    if node["node_type"] != "op":
        return 0
    return 1 + _count_ops(node["left"]) + _count_ops(node["right"])


def _build_expr_node(
    num_params: int,
    gen: torch.Generator,
    depth: int,
    unused_params: List[int],
) -> Dict[str, Any]:
    """
    Recursively build an expression tree node.

    Node format (AST-style):

      - Op node:
        {
          "node_type": "op",
          "op": "add" | "sub" | "mul" | "mod",
          "left":  <node>,
          "right": <node>
        }

      - Variable leaf:
        {
          "node_type": "var",
          "index": <int>   # parameter index
        }

      - Constant leaf:
        {
          "node_type": "const",
          "value": <float>
        }

    Guarantee: every parameter index 0..num_params-1 is used
    at least once as a 'var' leaf somewhere in the tree.

    We enforce this by consuming from `unused_params` at leaves
    until it is empty.
    """
    # Base case: leaf node
    if depth <= 0:
        # If we still have unused parameters, we MUST create a var leaf
        if unused_params:
            idx = unused_params.pop()  # use this param index exactly once
            return {"node_type": "var", "index": idx}
        else:
            # All params used at least once; now we can sample var/const freely
            if torch.rand(1, generator=gen).item() < 0.5:
                return {
                    "node_type": "var",
                    "index": _sample_var_index(num_params, gen),
                }
            else:
                return {"node_type": "const", "value": _sample_const(gen)}

    # Internal node: build an op combining two sub-expressions
    op = _sample_op(gen)

    left_node = _build_expr_node(num_params, gen, depth - 1, unused_params)
    right_node = _build_expr_node(num_params, gen, depth - 1, unused_params)

    return {
        "node_type": "op",
        "op": op,
        "left": left_node,
        "right": right_node,
    }


def _build_computation_tree(num_params: int, gen: torch.Generator) -> Dict[str, Any]:
    """
    Build a computation tree as a nested AST.

    We choose the depth as a function of num_params so that the number
    of *op nodes* is at least num_params, and we ensure that every
    parameter index 0..num_params-1 appears at least once as a var leaf.
    """
    # Initial guess for depth based on num_params:
    # for a complete binary tree, #ops ≈ 2^d - 1
    d_min = math.ceil(math.log2(num_params + 1))  # ~so that 2^d - 1 >= num_params
    depth = max(2, d_min)  # at least 2 for a non-trivial tree

    max_tries = 10
    best_root = None
    best_ops = -1

    for _ in range(max_tries):
        # Start with all parameter indices, shuffled, so usage is random
        perm = torch.randperm(num_params, generator=gen).tolist()
        unused_params = perm[:]  # copy

        root = _build_expr_node(num_params, gen, depth=depth, unused_params=unused_params)

        # If some params remain unused, increase depth and retry
        if unused_params:
            depth += 1
            continue

        op_count = _count_ops(root)

        if op_count > best_ops:
            best_ops = op_count
            best_root = root

        if op_count >= num_params:
            break

        depth += 1

    if best_root is None:
        # Very unlikely, but fallback
        perm = torch.randperm(num_params, generator=gen).tolist()
        unused_params = perm[:]
        best_root = _build_expr_node(num_params, gen, depth=depth, unused_params=unused_params)

    tree = {
        "num_params": num_params,
        "root": best_root,
    }
    return tree


def _save_tree_json(tree: Dict[str, Any], num_params: int) -> Path:
    """
    Save the computation tree as a nested JSON file next to this Python file.

    Filename: computation_tree_<num_params>.json
    """
    path = Path(__file__).with_name(f"computation_tree_{num_params}.json")
    with path.open("w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2)
    return path


# ---------------------------------------------------------------------------
# Emit executable Python for a tree
# ---------------------------------------------------------------------------

def _node_to_statements(
    node: Dict[str, Any],
    lines: List[str],
    counter: List[int],
) -> str:
    """
    Recursively convert the AST into imperative Python statements.

    Returns the variable name (or literal) that represents the value of `node`.
    """
    node_type = node["node_type"]
    if node_type == "var":
        return f"p[{int(node['index'])}]"
    if node_type == "const":
        return repr(float(node["value"]))
    if node_type != "op":
        raise ValueError(f"Unknown node_type: {node_type}")

    left_expr = _node_to_statements(node["left"], lines, counter)
    right_expr = _node_to_statements(node["right"], lines, counter)

    var_name = f"t{counter[0]}"
    counter[0] += 1

    op = node["op"]
    if op == "add":
        expr = f"{left_expr} + {right_expr}"
    elif op == "sub":
        expr = f"{left_expr} - {right_expr}"
    elif op == "mul":
        expr = f"{left_expr} * {right_expr}"
    elif op == "mod":
        expr = f"_mod({left_expr}, {right_expr})"
    else:
        raise ValueError(f"Unsupported op: {op}")

    lines.append(f"{var_name} = {expr}")
    return var_name


def _tree_to_python_code(tree: Dict[str, Any]) -> str:
    """Render the computation tree as a self-contained Python module."""
    num_params = int(tree["num_params"])
    lines: List[str] = []
    counter = [0]
    root_expr = _node_to_statements(tree["root"], lines, counter)

    code_lines = [
        "# Auto-generated by utility_sim.py; do not edit by hand.",
        f"# num_params = {num_params}",
        "",
        "def evaluate(params):",
        f"    \"\"\"Evaluate the computation tree with {num_params} parameters.\"\"\"",
        "    p = list(params)",
        f"    if len(p) < {num_params}:",
        f"        raise ValueError(f\"Expected at least {num_params} parameters, got {{len(p)}}.\")",
        "",
        "    def _mod(a, b):",
        "        # Safe modulus that avoids ZeroDivisionError.",
        "        if b == 0:",
        "            return 0.0",
        "        return a % b",
        "",
    ]

    if lines:
        code_lines.extend(f"    {stmt}" for stmt in lines)
    code_lines.append(f"    return {root_expr}")
    code_lines.extend(
        [
            "",
            "if __name__ == \"__main__\":",
            f"    sample = [0.5 for _ in range({num_params})]",
            "    print(evaluate(sample))",
            "",
        ]
    )

    return "\n".join(code_lines)


def _save_tree_python(tree: Dict[str, Any], num_params: int) -> Path:
    """
    Save executable Python that evaluates the computation tree.

    Filename: computation_tree_<num_params>_code.py
    """
    path = Path(__file__).with_name(f"computation_tree_{num_params}_code.py")
    code = _tree_to_python_code(tree)
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Simple toy simulator (fallback)
# ---------------------------------------------------------------------------

def toy_sim(params, return_intermediates: bool = False):
    """
    Lightweight fallback simulation over [0,1]^d that returns a single scalar.

    If return_intermediates is True, returns (final_value, {"score": score}).
    """
    x = torch.as_tensor(params, dtype=torch.double)
    if x.numel() == 0:
        raise ValueError("toy_sim expects at least one parameter.")
    # Smooth, nontrivial function
    score = torch.sin(2 * math.pi * x).sum() + 0.5 * (x ** 2).sum()
    final_value = float(score.item())
    if return_intermediates:
        return final_value, {"score": final_value}
    return final_value


if __name__ == "__main__":
    for n in (8, 36, 64, 128):
        print(f"\n=== Generating tree for num_params = {n} ===")
        gen = _get_generator(n)
        tree = _build_computation_tree(n, gen)
        out_path = _save_tree_json(tree, n)
        code_path = _save_tree_python(tree, n)

        # quick sanity info
        print("Saved to:", out_path)
        print("Python evaluator:", code_path)
        print("Tree num_params:", tree["num_params"])
        print("Root node_type:", tree["root"]["node_type"])
