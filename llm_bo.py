"""
importance_pipeline.py

Prototype of the "LLM + intermediates + composite surrogate" idea on toy_sim:

- 10 parameters in [0,1]
- known clusters (standing in for LLM-derived structure)
- small Latin hypercube experiments per cluster
- fit ARD GPs to all intermediates + final objective
- derive per-parameter importance from GP lengthscales
- simple sequential design step that targets "uncertain" parameters

Requirements:
    pip install torch botorch gpytorch matplotlib
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll

from llm_cluster import get_clusters
from llm_prior import (
    PriorNetwork,
    build_prior_network,
    load_prior,
    save_prior,
)
from utility_sim import DEFAULT_NUM_PARAMS, toy_sim  # <-- your function


torch.set_default_dtype(torch.double)
device = torch.device("cpu")
ROOT = Path(__file__).resolve().parent
CLUSTER_CACHE_PATH = ROOT / "llm_cluster.cache.json"
PRIOR_CACHE_PATH = ROOT / "llm_prior.cache.json"
CONTEXT_PATHS: Sequence[Path] = (
    ROOT / "utility_sim.py",
    ROOT / "utility_spec_log.txt",
)
NUM_PARAMS = DEFAULT_NUM_PARAMS


# -----------------------------
# 1. Parameter clusters ("LLM graph")
# -----------------------------

_CACHED_CLUSTERS: Optional[Dict[str, List[int]]] = None
_PRIOR_NETWORK: Optional[PriorNetwork] = None
_PRIOR_SCORES: Optional[torch.Tensor] = None


def _context_fingerprint(paths: Sequence[Path]) -> List[Dict[str, object]]:
    fingerprint: List[Dict[str, object]] = []
    for path in paths:
        entry: Dict[str, object] = {"path": str(path)}
        if path.exists():
            data = path.read_bytes()
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            stats = path.stat()
            entry["size"] = stats.st_size
            entry["mtime"] = stats.st_mtime
        else:
            entry["missing"] = True
        fingerprint.append(entry)
    return fingerprint


def _cluster_prompt(num_params: int) -> str:
    return (
        "You are an energy systems planning expert. We are optimizing "
        f"{num_params} normalized parameters, indexed p0..p{num_params - 1}. "
        "Use the provided context to infer meaningful parameter clusters and "
        "output them as JSON.\n\nConstraints:\n"
        "1. Each parameter index must appear in at least one cluster (duplicates allowed).\n"
        f"2. All indices 0 through {num_params - 1} must be present overall.\n"
        "3. Cluster names should be short but descriptive.\n"
        "4. Respond with a single JSON object: keys are cluster names, values are arrays of indices."
    )


def _load_or_request_clusters(
    *,
    cache_path: Path = CLUSTER_CACHE_PATH,
    force_refresh: bool = False,
) -> Dict[str, List[int]]:
    """
    Load cached clusters if available, otherwise call the OpenAI helper.
    """
    fingerprint_expected = _context_fingerprint(CONTEXT_PATHS)
    if not force_refresh and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if "clusters" in payload:
                metadata = payload.get("metadata")
                clusters_raw = payload["clusters"]
            else:  # legacy format: raw dict
                metadata = None
                clusters_raw = payload
            if (
                not metadata
                or metadata.get("context_fingerprint") != fingerprint_expected
                or metadata.get("num_params") != NUM_PARAMS
            ):
                raise ValueError("Cluster cache fingerprint mismatch.")
            return {
                str(k): [int(v) for v in vals]
                for k, vals in clusters_raw.items()
            }
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: failed to load cached clusters ({exc}); refreshing.")

    # Fall back to structural clusters derived directly from the computation tree JSON.
    # This avoids any reliance on an OpenAI API key.
    clusters = get_clusters(num_params=NUM_PARAMS)

    fingerprint = _context_fingerprint(CONTEXT_PATHS)
    payload = {
        "clusters": clusters,
        "metadata": {
            "context_paths": [str(p) for p in CONTEXT_PATHS],
            "context_fingerprint": fingerprint,
            "num_params": NUM_PARAMS,
        },
    }
    try:
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:  # pragma: no cover - cache best-effort
        print(f"Warning: unable to write cluster cache ({exc}).")
    return clusters


def _prior_scores_from_network(network: PriorNetwork) -> torch.Tensor:
    """
    Collapse the structural prior graph into per-parameter importance scores.
    """
    num_params = len(network.params)
    intermediate_names = list(network.intermediates)
    objective_names = list(network.objectives)
    h_index = {name: idx for idx, name in enumerate(intermediate_names)}

    param_to_intermediate = network.param_to_intermediate_matrix()
    intermediate_to_objective = network.intermediate_to_objective_matrix()

    scores = torch.zeros(num_params, dtype=torch.double)
    for p_idx in range(num_params):
        best_prob = 0.0
        for h_name in intermediate_names:
            p_probs = param_to_intermediate.get(h_name)
            if not p_probs:
                continue
            p_prob = float(p_probs[p_idx])
            if p_prob <= 0.0:
                continue
            h_idx = h_index[h_name]
            obj_prob = max(
                (float(intermediate_to_objective[obj][h_idx]) for obj in objective_names),
                default=0.0,
            )
            combined = p_prob * obj_prob
            if combined > best_prob:
                best_prob = combined
        scores[p_idx] = best_prob

    max_val = scores.max().item()
    if max_val > 0:
        scores = scores / max_val
    return scores


def _load_or_request_prior(
    *,
    cache_path: Path = PRIOR_CACHE_PATH,
    force_refresh: bool = False,
) -> Optional[PriorNetwork]:
    """
    Load a cached structural prior or call the OpenAI helper as a fallback.
    """
    fingerprint_expected = _context_fingerprint(CONTEXT_PATHS)
    if not force_refresh and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            metadata = payload.get("metadata")
            if (
                not metadata
                or metadata.get("context_fingerprint") != fingerprint_expected
                or metadata.get("num_params") != NUM_PARAMS
            ):
                raise ValueError("LLM prior cache fingerprint mismatch.")
            return load_prior(cache_path)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: failed to load prior cache ({exc}); rebuilding.")

    try:
        network = build_prior_network(context_paths=CONTEXT_PATHS)
    except Exception as exc:
        print(
            "Warning: unable to build LLM structural prior "
            f"(reason: {exc}). Continuing without it."
        )
        return None

    fingerprint_saved = _context_fingerprint(CONTEXT_PATHS)
    metadata = {
        "context_paths": [str(p) for p in CONTEXT_PATHS],
        "context_fingerprint": fingerprint_saved,
        "num_params": NUM_PARAMS,
    }

    try:
        save_prior(network, cache_path, metadata=metadata)
    except Exception as exc:  # pragma: no cover - cache best-effort
        print(f"Warning: unable to save prior cache ({exc}).")
    return network


def get_cluster_mapping(force_refresh: bool = False) -> Dict[str, List[int]]:
    global _CACHED_CLUSTERS
    if force_refresh or _CACHED_CLUSTERS is None:
        _CACHED_CLUSTERS = _load_or_request_clusters(force_refresh=force_refresh)
    return _CACHED_CLUSTERS


def get_prior_network(force_refresh: bool = False) -> Optional[PriorNetwork]:
    global _PRIOR_NETWORK, _PRIOR_SCORES
    if force_refresh or _PRIOR_NETWORK is None:
        _PRIOR_NETWORK = _load_or_request_prior(force_refresh=force_refresh)
        _PRIOR_SCORES = None  # will be recomputed lazily
    return _PRIOR_NETWORK


def get_prior_scores(force_refresh: bool = False) -> Optional[torch.Tensor]:
    global _PRIOR_SCORES
    network = get_prior_network(force_refresh=force_refresh)
    if network is None:
        _PRIOR_SCORES = None
        return None

    if force_refresh or _PRIOR_SCORES is None:
        _PRIOR_SCORES = _prior_scores_from_network(network)
    return _PRIOR_SCORES


# -----------------------------
# 2. Latin hypercube sampling
# -----------------------------

def latin_hypercube(n_samples: int, dim: int) -> torch.Tensor:
    """Simple Latin hypercube in [0,1]^dim."""
    seg = torch.linspace(0.0, 1.0, n_samples + 1)
    points = []
    for d in range(dim):
        # sample one point from each segment and shuffle
        samples_1d = []
        for i in range(n_samples):
            low, high = seg[i].item(), seg[i + 1].item()
            samples_1d.append(random.uniform(low, high))
        random.shuffle(samples_1d)
        points.append(samples_1d)
    X = torch.tensor(points, dtype=torch.double).T  # shape (n_samples, dim)
    return X


def cluster_design(
    cluster_dims: List[int],
    baseline: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    """
    Latin hypercube restricted to cluster_dims; others fixed at baseline.

    Returns X of shape (n_samples, D).
    """
    D = baseline.numel()
    X = baseline.repeat(n_samples, 1)
    lhs = latin_hypercube(n_samples, len(cluster_dims))
    for j, d in enumerate(cluster_dims):
        X[:, d] = lhs[:, j]
    return X


# -----------------------------
# 3. Run experiments and log intermediates
# -----------------------------

def run_experiments_per_cluster(
    n_per_cluster: int = 32,
    baseline_val: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    For each cluster, run a small LHS where only that cluster varies.

    Returns:
        X_all: (N, NUM_PARAMS) input points
        H_all: dict of name -> (N, 1) intermediate tensors
        Y_all: (N, 1) final values
    """
    baseline = torch.full((NUM_PARAMS,), baseline_val, dtype=torch.double)
    clusters = get_cluster_mapping()
    X_list = []
    H_list = []
    Y_list = []

    for cname, dims in clusters.items():
        X_cluster = cluster_design(dims, baseline, n_per_cluster)
    for x in X_cluster:
            # toy_sim expects list/array of NUM_PARAMS floats
        y, h = toy_sim(list(x.detach().cpu().numpy()), return_intermediates=True)
        X_list.append(x)
        Y_list.append(y)
        H_list.append(h)

    X_all = torch.stack(X_list, dim=0)
    Y_all = torch.tensor(Y_list, dtype=torch.double).unsqueeze(-1)

    def _extract_scalar(value) -> Optional[float]:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.item())
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    H_all: Dict[str, torch.Tensor] = {}
    skipped_keys: List[str] = []
    for k in sorted(H_list[0].keys()):
        vals: List[float] = []
        valid = True
        for h in H_list:
            scalar = _extract_scalar(h[k])
            if scalar is None:
                valid = False
                break
            vals.append(scalar)
        if not valid:
            skipped_keys.append(k)
            continue
        H_all[k] = torch.tensor(vals, dtype=torch.double).unsqueeze(-1)

    if skipped_keys:
        print(
            "Skipped non-scalar intermediates:",
            ", ".join(skipped_keys),
        )

    return X_all, H_all, Y_all


# -----------------------------
# 4. Fit ARD GPs per output
# -----------------------------

def fit_gp_ard(X: torch.Tensor, y: torch.Tensor) -> SingleTaskGP:
    """
    Fit an ARD GP to one scalar output.

    X: (N, D)
    y: (N, 1)
    """
    # Standardize output for stability
    model = SingleTaskGP(
        X,
        y,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def extract_importance_from_gp(model: SingleTaskGP) -> torch.Tensor:
    """
    Importance ~ 1 / lengthscale.

    Returns:
        importance: (D,) tensor
    """
    # Pull ARD lengthscales regardless of kernel nesting (ScaleKernel -> RBF, etc.).
    covar = model.covar_module
    if hasattr(covar, "base_kernel") and hasattr(covar.base_kernel, "lengthscale"):
        ls = covar.base_kernel.lengthscale
    elif hasattr(covar, "lengthscale"):
        ls = covar.lengthscale
    else:
        raise AttributeError(
            "Unable to locate lengthscale on GP kernel; expected RBF/ScaleKernel."
        )
    ls = ls.detach().view(-1)
    # Avoid divide-by-zero
    ls = torch.clamp(ls, min=1e-4)
    importance = 1.0 / ls
    # Normalize to [0,1] for easier comparison
    importance = importance / importance.max()
    return importance


# -----------------------------
# 5. Global parameter importance & classification
# -----------------------------

def compute_importances(
    X: torch.Tensor,
    H: Dict[str, torch.Tensor],
    Y: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Fit GPs for each intermediate & final, return per-output and global importance.

    Returns:
        per_output_importance: dict name -> (D,) tensor
        global_importance: (D,) tensor aggregated across outputs (max)
    """
    per_output_importance: Dict[str, torch.Tensor] = {}

    # Fit for intermediates
    for name, h_vals in H.items():
        model = fit_gp_ard(X, h_vals)
        imp = extract_importance_from_gp(model)
        per_output_importance[name] = imp

    # Fit for final objective
    model_final = fit_gp_ard(X, Y)
    imp_final = extract_importance_from_gp(model_final)
    per_output_importance["final"] = imp_final

    # Aggregate: global importance = max importance across outputs
    D = X.shape[1]
    global_imp = torch.zeros(D, dtype=torch.double)
    for d in range(D):
        vals = [per_output_importance[o][d].item() for o in per_output_importance]
        global_imp[d] = max(vals)

    return per_output_importance, global_imp


def classify_importance(
    global_imp: torch.Tensor,
    threshold: float = 0.3,
) -> List[bool]:
    """
    Classify each parameter as important or not, based on global importance.

    threshold is on [0,1] because we normalized importances.
    """
    return [v >= threshold for v in global_imp]


# -----------------------------
# 6. Simple sequential design targeting "uncertain" params
# -----------------------------

def sequential_refinement(
    X_init: torch.Tensor,
    H_init: Dict[str, torch.Tensor],
    Y_init: torch.Tensor,
    n_rounds: int = 3,
    n_new_per_round: int = 20,
    prior_scores: Optional[torch.Tensor] = None,
    prior_weight: float = 0.3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    Simple heuristic sequential design:

    - Compute global importance.
    - Mark params "important" / "unimportant" with a mid-level threshold.
    - Define "uncertainty" as closeness of importance to threshold.
    - Sample new points that vary parameters with high uncertainty more.

    This is *not* full mutual-information-based design, but captures the spirit.
    """
    X = X_init.clone()
    H = {k: v.clone() for k, v in H_init.items()}
    Y = Y_init.clone()
    if prior_scores is not None and prior_scores.numel() != X.shape[1]:
        print(
            "Warning: mismatched LLM prior dimension; ignoring structural prior."
        )
        prior_scores = None

    for r in range(n_rounds):
        print(f"\n=== Sequential round {r} ===")
        per_output_imp, global_imp = compute_importances(X, H, Y)

        print(
            "Bayesian importance:",
            ["%.2f" % v for v in global_imp.tolist()],
        )

        if prior_scores is not None:
            blended_imp = (
                (1.0 - prior_weight) * global_imp
                + prior_weight * prior_scores.to(global_imp)
            )
            print(
                "LLM prior importance:",
                ["%.2f" % v for v in prior_scores.tolist()],
            )
            print(
                "Combined importance:",
                ["%.2f" % v for v in blended_imp.tolist()],
            )
            imp_for_threshold = blended_imp
        else:
            imp_for_threshold = global_imp

        # Threshold in the middle of [0,1]
        thr = 0.5 * (
            imp_for_threshold.min().item() + imp_for_threshold.max().item()
        )
        important_flags = classify_importance(imp_for_threshold, threshold=thr)

        print("Important flags:", important_flags)

        # Uncertainty: how close each importance is to threshold
        denom = max(
            1e-6,
            (imp_for_threshold.max() - imp_for_threshold.min()).item(),
        )
        uncertainty = 1.0 - torch.abs(imp_for_threshold - thr) / denom
        # Normalize to [0,1]
        uncertainty = torch.clamp(uncertainty, 0.0, 1.0)

        print("Uncertainty:", ["%.2f" % v for v in uncertainty.tolist()])

        # Sample new points: emphasize changing uncertain dimensions
        D = X.shape[1]
        for _ in range(n_new_per_round):
            x = torch.zeros(D, dtype=torch.double)
            for d in range(D):
                # High-uncertainty params: sample full [0,1]
                # Low-uncertainty params: sample near 0.5
                if uncertainty[d] > 0.5:
                    x[d] = random.random()
                else:
                    # small Gaussian around 0.5
                    val = random.gauss(0.5, 0.1)
                    x[d] = max(0.0, min(1.0, val))
            y, h = toy_sim(list(x.detach().cpu().numpy()), return_intermediates=True)
            X = torch.cat([X, x.unsqueeze(0)], dim=0)
            Y = torch.cat([Y, torch.tensor([[y]], dtype=torch.double)], dim=0)
            for k in H.keys():
                H[k] = torch.cat(
                    [H[k], torch.tensor([[h[k]]], dtype=torch.double)], dim=0
                )

    return X, H, Y


# -----------------------------
# 7. Reporting helpers
# -----------------------------

def print_per_output_importance(per_output_imp: Dict[str, torch.Tensor]):
    print("\nPer-output importance (normalized, higher = more important):")
    for name, imp in per_output_imp.items():
        vals = ", ".join(f"{v:.2f}" for v in imp.tolist())
        print(f"  {name:12s}: [{vals}]")


# -----------------------------
# 8. Main
# -----------------------------

def main():
    clusters = get_cluster_mapping()
    print("Using LLM clusters:", json.dumps(clusters, indent=2))

    prior_scores = get_prior_scores()
    prior_network = get_prior_network()
    if prior_network is not None:
        print(
            f"Loaded LLM structural prior graph with "
            f"{len(prior_network.params)} params, "
            f"{len(prior_network.intermediates)} intermediates, "
            f"{len(prior_network.objectives)} objectives, "
            f"and {len(prior_network.edges)} edges."
        )
    if prior_scores is not None:
        print(
            "LLM structural prior importance (normalized):",
            ["%.2f" % v for v in prior_scores.tolist()],
        )
    else:
        print("LLM structural prior unavailable; proceeding data-driven only.")

    # Step 1: initial per-cluster experiments
    X0, H0, Y0 = run_experiments_per_cluster(n_per_cluster=32, baseline_val=0.5)
    print(f"Initial design: {X0.shape[0]} evaluations")

    # Step 2: compute initial importance
    per_out_imp0, global_imp0 = compute_importances(X0, H0, Y0)
    print_per_output_importance(per_out_imp0)

    # Step 3: sequential refinement focusing on uncertain params
    Xf, Hf, Yf = sequential_refinement(
        X_init=X0,
        H_init=H0,
        Y_init=Y0,
        n_rounds=3,
        n_new_per_round=20,
        prior_scores=prior_scores,
    )

    # Step 4: importance after refinement
    per_out_imp_f, global_imp_f = compute_importances(Xf, Hf, Yf)
    print("\nAfter sequential refinement:")
    print_per_output_importance(per_out_imp_f)


if __name__ == "__main__":
    main()
