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

import math
import random
from typing import Dict, List, Tuple

import torch
import matplotlib.pyplot as plt

from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll

from llm_cluster import get_clusters
from utility_sim import toy_sim  # <-- your function


torch.set_default_dtype(torch.double)
device = torch.device("cpu")


# -----------------------------
# 1. Parameter clusters ("LLM graph")
# -----------------------------

# These clusters reflect the true structure of toy_sim, pretending an LLM discovered them.
CLUSTERS = get_clusters()

# Prior "LLM belief" about which parameters affect which intermediates
# (1 = believed important, 0 = believed irrelevant)
LLM_PRIOR: Dict[str, List[int]] = {
    "demand":      [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "congestion":  [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    "capacity":    [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    "reliability":[0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
    "penalty":     [0, 0, 1, 1, 0, 0, 1, 1, 0, 0],  # uses congestion + reliability in the code
    "imbalance":   [1, 1, 0, 0, 1, 1, 0, 0, 1, 0],
    "stability":   [0, 0, 1, 1, 1, 1, 0, 0, 0, 1],
    "unserved":    [1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
    "utilization": [1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
    "final":       [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # conservative prior: all can matter
}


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
        X_all: (N, 10) input points
        H_all: dict of name -> (N, 1) intermediate tensors
        Y_all: (N, 1) final values
    """
    baseline = torch.full((10,), baseline_val, dtype=torch.double)
    X_list = []
    H_list = []
    Y_list = []

    for cname, dims in CLUSTERS.items():
        X_cluster = cluster_design(dims, baseline, n_per_cluster)
        for x in X_cluster:
            # toy_sim expects list/array of 10 floats
            y, h = toy_sim(list(x.detach().cpu().numpy()), return_intermediates=True)
            X_list.append(x)
            Y_list.append(y)
            H_list.append(h)

    X_all = torch.stack(X_list, dim=0)
    Y_all = torch.tensor(Y_list, dtype=torch.double).unsqueeze(-1)

    # collect intermediates as tensors
    all_keys = sorted(H_list[0].keys())
    H_all: Dict[str, torch.Tensor] = {}
    for k in all_keys:
        H_all[k] = torch.tensor(
            [h[k] for h in H_list], dtype=torch.double
        ).unsqueeze(-1)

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

    for r in range(n_rounds):
        print(f"\n=== Sequential round {r} ===")
        per_output_imp, global_imp = compute_importances(X, H, Y)

        # Threshold in the middle of [0,1]
        thr = 0.5 * (global_imp.min().item() + global_imp.max().item())
        important_flags = classify_importance(global_imp, threshold=thr)

        print("Global importance:", ["%.2f" % v for v in global_imp.tolist()])
        print("Important flags:", important_flags)

        # Uncertainty: how close each importance is to threshold
        uncertainty = 1.0 - torch.abs(global_imp - thr) / max(1e-6, (global_imp.max() - global_imp.min()).item())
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
# 7. Visualization helpers
# -----------------------------

def plot_global_importance(global_imp: torch.Tensor):
    D = global_imp.numel()
    plt.figure(figsize=(8, 4))
    plt.bar(range(D), global_imp.detach().cpu().numpy())
    plt.xlabel("Parameter index")
    plt.ylabel("Global importance (normalized)")
    plt.title("Global parameter importance from composite GP")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()


def print_per_output_importance(per_output_imp: Dict[str, torch.Tensor]):
    print("\nPer-output importance (normalized, higher = more important):")
    for name, imp in per_output_imp.items():
        vals = ", ".join(f"{v:.2f}" for v in imp.tolist())
        print(f"  {name:12s}: [{vals}]")


# -----------------------------
# 8. Main
# -----------------------------

def main():
    # Step 1: initial per-cluster experiments
    X0, H0, Y0 = run_experiments_per_cluster(n_per_cluster=32, baseline_val=0.5)
    print(f"Initial design: {X0.shape[0]} evaluations")

    # Step 2: compute initial importance
    per_out_imp0, global_imp0 = compute_importances(X0, H0, Y0)
    print_per_output_importance(per_out_imp0)
    plot_global_importance(global_imp0)

    # Step 3: sequential refinement focusing on uncertain params
    Xf, Hf, Yf = sequential_refinement(
        X_init=X0,
        H_init=H0,
        Y_init=Y0,
        n_rounds=3,
        n_new_per_round=20,
    )

    # Step 4: importance after refinement
    per_out_imp_f, global_imp_f = compute_importances(Xf, Hf, Yf)
    print("\nAfter sequential refinement:")
    print_per_output_importance(per_out_imp_f)
    plot_global_importance(global_imp_f)


if __name__ == "__main__":
    main()
