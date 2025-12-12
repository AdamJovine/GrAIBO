"""
saasbo_on_important.py

1. Use composite GP on intermediates + final objective to classify which of
   the 10 parameters are "important".
2. Run SAASBO only on those important parameters.
3. Map active-dim points back to full 10D by fixing inactive params to 0.5.

Requirements:
    pip install torch botorch gpytorch matplotlib
"""

import json
import random
from typing import Dict, List, Optional, Tuple

import torch
try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency for plotting only
    plt = None

from botorch.models import SaasFullyBayesianSingleTaskGP
from botorch.fit import fit_fully_bayesian_model_nuts

from botorch.utils.sampling import draw_sobol_samples
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf

from llm_bo import (
    compute_importances,
    get_cluster_mapping,
    get_prior_network,
    get_prior_scores,
)
from utility_sim import  toy_sim  # <-- your toy simulation

torch.set_default_dtype(torch.double)
device = torch.device("cpu")


# -----------------------------
# 1. Parameter clusters
# -----------------------------
NUM_PARAMS = 128
CLUSTERS = get_cluster_mapping()
# Preferred baseline per parameter (updated using LLM prior signs)
PREFERRED_BASELINE = torch.full((NUM_PARAMS,), 0.5, dtype=torch.double)


def _scores_from_prior_network(prior_network) -> torch.Tensor:
    """
    Combine edge probabilities in the prior network into per-parameter scores.

    For each param -> intermediate edge, multiply by the strongest
    intermediate -> objective edge; take the max over intermediates and
    normalize to a maximum of 1.0.
    """
    num_params = len(getattr(prior_network, "params", []) or [])
    if num_params == 0:
        return torch.zeros(NUM_PARAMS, dtype=torch.double)

    param_to_intermediate = prior_network.param_to_intermediate_matrix()
    intermediate_to_objective = prior_network.intermediate_to_objective_matrix()
    intermediates = list(getattr(prior_network, "intermediates", []) or [])
    objectives = list(getattr(prior_network, "objectives", []) or [])

    scores = torch.zeros(num_params, dtype=torch.double)
    for p_idx in range(num_params):
        best = 0.0
        for h_name in intermediates:
            p_probs = param_to_intermediate.get(h_name)
            if not p_probs:
                continue
            p_prob = float(p_probs[p_idx])
            if p_prob <= 0:
                continue
            # strongest link from this intermediate to any objective
            obj_prob = 0.0
            h_idx = intermediates.index(h_name)
            for obj in objectives:
                obj_probs = intermediate_to_objective.get(obj)
                if not obj_probs:
                    continue
                obj_prob = max(obj_prob, float(obj_probs[h_idx]))
            combined = p_prob * obj_prob if obj_prob > 0 else p_prob
            if combined > best:
                best = combined
        scores[p_idx] = best

    if scores.numel() and scores.max().item() > 0:
        scores = scores / scores.max()
    return scores


def _preferred_value_from_edge(edge) -> float:
    """Map LLM sign to a preferred value in [0,1]."""
    sign = getattr(edge, "sign", "unknown") or "unknown"
    monot = getattr(edge, "monotonicity", "unknown") or "unknown"
    if sign == "negative" and monot != "non_monotonic":
        return 0.15
    if sign == "positive" and monot != "non_monotonic":
        return 0.85
    return 0.5


def _update_preferred_baseline(prior_network) -> None:
    """Set PREFERRED_BASELINE based on LLM prior edge signs."""
    global PREFERRED_BASELINE
    if prior_network is None:
        PREFERRED_BASELINE = torch.full((NUM_PARAMS,), 0.5, dtype=torch.double)
        return
    target_len = NUM_PARAMS
    base: List[float] = []
    score_name = prior_network.intermediates[0] if prior_network.intermediates else None
    for i in range(target_len):
        pname = prior_network.params[i] if i < len(prior_network.params) else None
        edge = prior_network.find_edge(pname, score_name) if (pname and score_name) else None
        base.append(_preferred_value_from_edge(edge) if edge else 0.5)
    PREFERRED_BASELINE = torch.tensor(base, dtype=torch.double)


def _print_preferred_baseline() -> None:
    """Log a concise summary of the preferred baseline."""
    pos = (PREFERRED_BASELINE > 0.66).sum().item()
    neg = (PREFERRED_BASELINE < 0.34).sum().item()
    neutral = NUM_PARAMS - pos - neg
    print(
        f"Preferred baseline from LLM prior: pos={pos}, neg={neg}, neutral={neutral}. "
        f"Examples (first 8): {[round(v, 2) for v in PREFERRED_BASELINE[:8].tolist()]}"
    )


# -----------------------------
# 2. Latin hypercube helpers
# -----------------------------

def latin_hypercube(n_samples: int, dim: int) -> torch.Tensor:
    """Simple Latin hypercube in [0,1]^dim."""
    seg = torch.linspace(0.0, 1.0, n_samples + 1)
    points = []
    for d in range(dim):
        samples_1d = []
        for i in range(n_samples):
            low, high = seg[i].item(), seg[i + 1].item()
            samples_1d.append(random.uniform(low, high))
        random.shuffle(samples_1d)
        points.append(samples_1d)
    X = torch.tensor(points, dtype=torch.double).T  # (n_samples, dim)
    return X


def cluster_design(
    cluster_dims: List[int],
    baseline: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    """
    Latin hypercube restricted to cluster_dims; others fixed at baseline.

    Returns: X of shape (n_samples, D).
    """
    D = baseline.numel()
    X = baseline.repeat(n_samples, 1)
    lhs = latin_hypercube(n_samples, len(cluster_dims))
    for j, d in enumerate(cluster_dims):
        X[:, d] = lhs[:, j]
    return X


# -----------------------------
# 3. Composite experiments and intermediates
# -----------------------------

def run_experiments_per_cluster(
    n_per_cluster: int = 32,
    baseline_vec: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    For each cluster, run a small LHS where only that cluster varies.

    Returns:
        X_all: (N, NUM_PARAMS)
        H_all: dict name -> (N, 1) tensor
        Y_all: (N, 1)
    """
    baseline = baseline_vec if baseline_vec is not None else PREFERRED_BASELINE
    X_list = []
    H_list = []
    Y_list = []

    for cname, dims in CLUSTERS.items():
        X_cluster = cluster_design(dims, baseline, n_per_cluster)
        for x in X_cluster:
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
        print("Skipped non-scalar intermediates:", ", ".join(skipped_keys))

    return X_all, H_all, Y_all


# -----------------------------
# 4. Importance classification helpers
# -----------------------------

def classify_importance(
    global_imp: torch.Tensor,
    threshold: float = 0.3,
) -> List[bool]:
    """
    Classify params as important if global importance >= threshold.
    """
    return [v >= threshold for v in global_imp]


def get_important_parameters(
    n_per_cluster: int = 32,
    importance_threshold: float = 0.3,
    prior_weight: float = 0.3,
) -> Tuple[List[int], torch.Tensor]:
    """
    Run the composite experiment, compute importances, and return important indices.
    """
    prior_network = get_prior_network()
    if prior_network is not None:
        prior_scores = _scores_from_prior_network(prior_network)
    else:
        prior_scores = get_prior_scores()
        if prior_scores is not None and not isinstance(prior_scores, torch.Tensor):
            prior_scores = torch.tensor(prior_scores, dtype=torch.double)

    if prior_network is not None:
        print(
            f"LLM structural prior graph: "
            f"{len(prior_network.params)} params, "
            f"{len(prior_network.intermediates)} intermediates, "
            f"{len(prior_network.objectives)} objectives, "
            f"{len(prior_network.edges)} edges."
        )
        _update_preferred_baseline(prior_network)
        _print_preferred_baseline()
    else:
        _update_preferred_baseline(None)

    X0, H0, Y0 = run_experiments_per_cluster(n_per_cluster=n_per_cluster)
    per_out_imp, global_imp = compute_importances(X0, H0, Y0)

    print("\nPer-output importance (normalized):")
    for name, imp in per_out_imp.items():
        vals = ", ".join(f"{v:.2f}" for v in imp.tolist())
        print(f"  {name:12s}: [{vals}]")

    print("\nGP-derived global importance:", ["%.2f" % v for v in global_imp.tolist()])

    blended_imp = global_imp
    if prior_scores is not None:
        if prior_scores.numel() != global_imp.numel():
            print(
                "Warning: LLM prior dimension mismatch; ignoring structural prior."
            )
        else:
            prior_scores = prior_scores.to(global_imp)
            print(
                "LLM prior importance (normalized):",
                ["%.2f" % v for v in prior_scores.tolist()],
            )
            blended_imp = (1.0 - prior_weight) * global_imp + prior_weight * prior_scores
            print(
                "Combined importance:",
                ["%.2f" % v for v in blended_imp.tolist()],
            )

    flags = classify_importance(blended_imp, threshold=importance_threshold)
    important_indices = [i for i, flag in enumerate(flags) if flag]

    # Safety: if none classified important, fall back to all dims
    if not important_indices:
        important_indices = list(range(NUM_PARAMS))

    print(f"\nImportant parameter indices (threshold={importance_threshold}):",
          important_indices)

    return important_indices, blended_imp


# -----------------------------
# 5. SAASBO on active parameters
# -----------------------------

def expand_to_full(
    Z: torch.Tensor,
    active_indices: List[int],
    baseline_vec: torch.Tensor | None = None,
    D: int = NUM_PARAMS,
) -> torch.Tensor:
    """
    Map (n, k) active-dim points to (n, D) full space, fixing inactive dims at baseline.
    """
    n, k = Z.shape
    assert k == len(active_indices)
    baseline = baseline_vec if baseline_vec is not None else PREFERRED_BASELINE
    if baseline.numel() != D:
        raise ValueError(f"Baseline dimension mismatch: expected {D}, got {baseline.numel()}")
    X = baseline.repeat(n, 1)
    for j, idx in enumerate(active_indices):
        X[:, idx] = Z[:, j]
    return X


def eval_objective_active(
    Z: torch.Tensor,
    active_indices: List[int],
    baseline_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Evaluate toy_sim at points Z in active space, mapping to full 10D.

    Returns: (n, 1) tensor
    """
    X_full = expand_to_full(Z, active_indices, baseline_vec=baseline_vec, D=NUM_PARAMS)
    vals = []
    for row in X_full:
        y = toy_sim(list(row.detach().cpu().numpy()))
        vals.append(y)
    Y = torch.tensor(vals, dtype=torch.double).unsqueeze(-1)
    return Y


def generate_initial_data_active(
    active_indices: List[int],
    n_init: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sobol initial design in active dims only.
    """
    k = len(active_indices)
    bounds = torch.stack(
        [torch.zeros(k, dtype=torch.double), torch.ones(k, dtype=torch.double)]
    )
    Z_init = draw_sobol_samples(bounds=bounds, n=1, q=n_init).squeeze(0)

    def _bias_toward_baseline(Z: torch.Tensor) -> torch.Tensor:
        baseline = PREFERRED_BASELINE[active_indices]
        strength = 0.6  # 0=no bias, 1=collapse to baseline
        return torch.clamp(baseline + (Z - 0.5) * strength, 0.0, 1.0)

    Z_init = _bias_toward_baseline(Z_init)
    # Ensure at least one anchor at the preferred baseline
    baseline_row = PREFERRED_BASELINE[active_indices].unsqueeze(0)
    Z_init = torch.cat([baseline_row, Z_init], dim=0)

    Y_init = eval_objective_active(Z_init, active_indices)
    return Z_init, Y_init


def fit_saas_model_active(
    Z: torch.Tensor,
    Y: torch.Tensor,
) -> Tuple[SaasFullyBayesianSingleTaskGP, torch.Tensor, torch.Tensor]:
    """
    Fit SAAS GP in active subspace.
    """
    Y_mean = Y.mean()
    Y_std = Y.std() if Y.std() > 0 else torch.tensor(1.0, dtype=torch.double)
    Y_norm = (Y - Y_mean) / Y_std

    model = SaasFullyBayesianSingleTaskGP(Z, Y_norm)
    fit_fully_bayesian_model_nuts(
        model,
        warmup_steps=64,
        num_samples=128,
        thinning=1,
        disable_progbar=True,
    )
    return model, Y_mean, Y_std


def get_acquisition_function_active(
    model: SaasFullyBayesianSingleTaskGP,
    Z: torch.Tensor,
    Y: torch.Tensor,
    Y_mean: torch.Tensor,
    Y_std: torch.Tensor,
):
    best_f = (Y.max() - Y_mean) / Y_std
    sampler = SobolQMCNormalSampler(torch.Size([256]))
    qEI = qLogExpectedImprovement(
        model=model,
        best_f=best_f.item(),
        sampler=sampler,
    )
    return qEI


def optimize_acquisition_active(
    qEI,
    k: int,
    q: int = 4,
) -> torch.Tensor:
    bounds = torch.stack(
        [torch.zeros(k, dtype=torch.double), torch.ones(k, dtype=torch.double)]
    )
    Z_new, _ = optimize_acqf(
        acq_function=qEI,
        bounds=bounds,
        q=q,
        num_restarts=10,
        raw_samples=256,
        options={"maxiter": 200},
    )
    return Z_new


def saasbo_on_important(
    active_indices: List[int],
    n_init: int = 32,
    n_batches: int = 10,
    batch_size: int = 5,
):
    """
    Run SAASBO only on active_indices.
    """
    print("\n=== Running SAASBO in active subspace ===")
    print(f"Active parameter indices: {active_indices}")
    k = len(active_indices)

    Z_train, Y_train = generate_initial_data_active(active_indices, n_init=n_init)
    best_vals = []
    curr_best, _ = torch.max(Y_train, dim=0)
    best_vals.append(curr_best.item())
    print(f"[0] best = {curr_best.item():.4f}")

    for t in range(1, n_batches + 1):
        model, Y_mean, Y_std = fit_saas_model_active(Z_train, Y_train)
        qEI = get_acquisition_function_active(model, Z_train, Y_train, Y_mean, Y_std)
        Z_new = optimize_acquisition_active(qEI, k=k, q=batch_size)
        Y_new = eval_objective_active(Z_new, active_indices)

        Z_train = torch.cat([Z_train, Z_new], dim=0)
        Y_train = torch.cat([Y_train, Y_new], dim=0)

        curr_best, _ = torch.max(Y_train, dim=0)
        best_vals.append(curr_best.item())
        print(f"[{t}] best = {curr_best.item():.4f}")

    best_val, best_idx = torch.max(Y_train, dim=0)
    best_z = Z_train[best_idx.item()]
    best_x_full = expand_to_full(best_z.unsqueeze(0), active_indices).squeeze(0)

    return best_x_full, best_val.item(), best_vals


# -----------------------------
# 6. Plotting
# -----------------------------

def plot_best_values(best_vals: List[float], title: str = "", save_path: str | None = None, show: bool = True):
    if plt is None:
        raise ImportError("matplotlib is required for plotting. Install matplotlib to enable plot_best_values.")
    iters = list(range(len(best_vals)))
    plt.figure(figsize=(8, 4))
    plt.plot(iters, best_vals, marker="o")
    plt.xlabel("BO iteration")
    plt.ylabel("Best final_value so far")
    default_title = f"SAASBO on important parameters (d={NUM_PARAMS})"
    plt.title(title or default_title)
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    elif show:
        plt.show()


# -----------------------------
# 7. Main
# -----------------------------

def main():
    print("Using LLM clusters:", json.dumps(CLUSTERS, indent=2))
    # Step 1: classify important parameters using composite GP
    important_indices, global_imp = get_important_parameters(
        n_per_cluster=32,
        importance_threshold=0.3,
    )

    # Step 2: run SAASBO only on those parameters
    best_x, best_val, best_vals = saasbo_on_important(
        active_indices=important_indices,
        n_init=32,
        n_batches=10,
        batch_size=5,
    )

    print("\nFinal best value:", best_val)
    print("Best full 10D params:", best_x.tolist())

    # Step 3: plot optimization progress
    plot_best_values(best_vals, title="SAASBO on important parameters")


if __name__ == "__main__":
    main()
