"""
saasbo_on_important.py

1. Use composite GP on intermediates + final objective to classify which of
   the 10 parameters are "important".
2. Run SAASBO only on those important parameters.
3. Map active-dim points back to full 10D by fixing inactive params to 0.5.

Requirements:
    pip install torch botorch gpytorch matplotlib
"""

import random
from typing import Dict, List, Tuple

import torch
import matplotlib.pyplot as plt

from botorch.models import SingleTaskGP, SaasFullyBayesianSingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll, fit_fully_bayesian_model_nuts
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import ScaleKernel, RBFKernel

from botorch.utils.sampling import draw_sobol_samples
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf

from llm_cluster import get_clusters
from utility_sim import toy_sim  # <-- your toy simulation

torch.set_default_dtype(torch.double)
device = torch.device("cpu")


# -----------------------------
# 1. Parameter clusters
# -----------------------------

CLUSTERS = get_clusters()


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
    baseline_val: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    For each cluster, run a small LHS where only that cluster varies.

    Returns:
        X_all: (N, 10)
        H_all: dict name -> (N, 1) tensor
        Y_all: (N, 1)
    """
    baseline = torch.full((10,), baseline_val, dtype=torch.double)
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

    all_keys = sorted(H_list[0].keys())
    H_all: Dict[str, torch.Tensor] = {}
    for k in all_keys:
        H_all[k] = torch.tensor(
            [h[k] for h in H_list], dtype=torch.double
        ).unsqueeze(-1)

    return X_all, H_all, Y_all


# -----------------------------
# 4. ARD GPs & importance
# -----------------------------

def fit_gp_ard(X: torch.Tensor, y: torch.Tensor) -> SingleTaskGP:
    """Fit an ARD GP to one scalar output."""
    ard_num_dims = X.shape[-1]
    covar_module = ScaleKernel(RBFKernel(ard_num_dims=ard_num_dims))
    model = SingleTaskGP(
        X,
        y,
        covar_module=covar_module,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def extract_importance_from_gp(model: SingleTaskGP) -> torch.Tensor:
    """
    Importance ~ 1 / lengthscale, normalized to [0,1].
    """
    covar_module = model.covar_module
    base_kernel = getattr(covar_module, "base_kernel", covar_module)
    if not hasattr(base_kernel, "lengthscale"):
        raise AttributeError("Kernel does not expose lengthscale for importance extraction.")
    ls = base_kernel.lengthscale.detach().view(-1)
    ls = torch.clamp(ls, min=1e-4)
    imp = 1.0 / ls
    imp = imp / imp.max()
    return imp


def compute_importances(
    X: torch.Tensor,
    H: Dict[str, torch.Tensor],
    Y: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Fit GPs for each intermediate & final, return per-output and global importance.

    Global importance = max across outputs.
    """
    per_output_importance: Dict[str, torch.Tensor] = {}

    for name, h_vals in H.items():
        model = fit_gp_ard(X, h_vals)
        imp = extract_importance_from_gp(model)
        per_output_importance[name] = imp

    model_final = fit_gp_ard(X, Y)
    imp_final = extract_importance_from_gp(model_final)
    per_output_importance["final"] = imp_final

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
    Classify params as important if global importance >= threshold.
    """
    return [v >= threshold for v in global_imp]


def get_important_parameters(
    n_per_cluster: int = 32,
    importance_threshold: float = 0.3,
) -> Tuple[List[int], torch.Tensor]:
    """
    Run the composite experiment, compute importances, and return important indices.
    """
    X0, H0, Y0 = run_experiments_per_cluster(n_per_cluster=n_per_cluster)
    per_out_imp, global_imp = compute_importances(X0, H0, Y0)

    print("\nPer-output importance (normalized):")
    for name, imp in per_out_imp.items():
        vals = ", ".join(f"{v:.2f}" for v in imp.tolist())
        print(f"  {name:12s}: [{vals}]")

    print("\nGlobal importance:", ["%.2f" % v for v in global_imp.tolist()])

    flags = classify_importance(global_imp, threshold=importance_threshold)
    important_indices = [i for i, flag in enumerate(flags) if flag]

    # Safety: if none classified important, fall back to all dims
    if not important_indices:
        important_indices = list(range(10))

    print(f"\nImportant parameter indices (threshold={importance_threshold}):",
          important_indices)

    return important_indices, global_imp


# -----------------------------
# 5. SAASBO on active parameters
# -----------------------------

def expand_to_full(
    Z: torch.Tensor,
    active_indices: List[int],
    baseline_val: float = 0.5,
    D: int = 10,
) -> torch.Tensor:
    """
    Map (n, k) active-dim points to (n, D) full space, fixing inactive dims at baseline_val.
    """
    n, k = Z.shape
    assert k == len(active_indices)
    X = torch.full((n, D), baseline_val, dtype=torch.double)
    for j, idx in enumerate(active_indices):
        X[:, idx] = Z[:, j]
    return X


def eval_objective_active(
    Z: torch.Tensor,
    active_indices: List[int],
    baseline_val: float = 0.5,
) -> torch.Tensor:
    """
    Evaluate toy_sim at points Z in active space, mapping to full 10D.

    Returns: (n, 1) tensor
    """
    X_full = expand_to_full(Z, active_indices, baseline_val=baseline_val, D=10)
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

def plot_best_values(best_vals: List[float], title: str = ""):
    iters = list(range(len(best_vals)))
    plt.figure(figsize=(8, 4))
    plt.plot(iters, best_vals, marker="o")
    plt.xlabel("BO iteration")
    plt.ylabel("Best final_value so far")
    plt.title(title or "SAASBO on important parameters")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# -----------------------------
# 7. Main
# -----------------------------

def main():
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
