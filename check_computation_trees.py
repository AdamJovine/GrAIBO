"""Quick check that generated computation tree code matches the JSON AST."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, Sequence


def _safe_mod(a: float, b: float) -> float:
    return 0.0 if b == 0 else a % b


def _eval_tree(node: Dict[str, Any], params: Sequence[float]) -> float:
    node_type = node["node_type"]
    if node_type == "var":
        return float(params[int(node["index"])])
    if node_type == "const":
        return float(node["value"])
    if node_type != "op":
        raise ValueError(f"Unknown node_type: {node_type}")

    left = _eval_tree(node["left"], params)
    right = _eval_tree(node["right"], params)
    op = node["op"]
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    if op == "mod":
        return _safe_mod(left, right)
    raise ValueError(f"Unsupported op: {op}")


def _load_tree(num_params: int, base_dir: Path) -> Dict[str, Any]:
    path = base_dir / f"computation_tree_{num_params}.json"
    with path.open("r", encoding="utf-8") as f:
        tree = json.load(f)
    reported = int(tree.get("num_params", num_params))
    if reported != num_params:
        raise ValueError(f"Tree file {path} reports num_params={reported}, expected {num_params}.")
    return tree


def _load_evaluator(num_params: int, base_dir: Path) -> Callable[[Sequence[float]], float]:
    path = base_dir / f"computation_tree_{num_params}_code.py"
    if not path.exists():
        raise FileNotFoundError(f"Evaluator file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"ct_{num_params}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[arg-type]
    if not hasattr(module, "evaluate"):
        raise AttributeError(f"{path} does not define an evaluate(params) function.")
    return getattr(module, "evaluate")


def _discover_trees(base_dir: Path) -> list[int]:
    nums = []
    for py_path in base_dir.glob("computation_tree_*_code.py"):
        parts = py_path.stem.split("_")
        if len(parts) >= 3 and parts[2].isdigit():
            n = int(parts[2])
            if (base_dir / f"computation_tree_{n}.json").exists():
                nums.append(n)
    return sorted(set(nums))


def check_one(num_params: int, trials: int, tol: float, base_dir: Path) -> None:
    tree = _load_tree(num_params, base_dir)
    evaluator = _load_evaluator(num_params, base_dir)
    for i in range(trials):
        params = [random.uniform(-2.0, 2.0) for _ in range(num_params)]
        expected = _eval_tree(tree["root"], params)
        actual = float(evaluator(params))
        if not math.isclose(expected, actual, rel_tol=tol, abs_tol=tol):
            raise AssertionError(
                f"Mismatch for n={num_params}, trial={i}: expected {expected}, got {actual}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare computation_tree_<n>_code.py outputs against the JSON AST."
    )
    parser.add_argument(
        "num_params",
        nargs="*",
        type=int,
        help="Parameter counts to check (defaults to all computation_tree_* files).",
    )
    parser.add_argument("-t", "--trials", type=int, default=5, help="Random trials per tree.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--tol", type=float, default=1e-9, help="Tolerance for equality check.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    targets = args.num_params or _discover_trees(base_dir)
    if not targets:
        raise SystemExit("No computation_tree files found to check.")

    random.seed(args.seed)
    for n in targets:
        check_one(n, args.trials, args.tol, base_dir)
        print(f"[ok] n={n}: {args.trials} trials matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
