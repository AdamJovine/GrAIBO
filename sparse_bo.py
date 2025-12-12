# run_bo.py
#
# Run sparse Bayesian Optimization (SAASBO-style) on toy_sim imported
# from utility_sim.py and plot the best final_value over iterations.
#
# Requirements:
#   pip install torch botorch gpytorch matplotlib
#

import torch
import matplotlib.pyplot as plt

from botorch.models import SaasFullyBayesianSingleTaskGP
from botorch.fit import fit_fully_bayesian_model_nuts
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler

from botorch.utils.sampling import draw_sobol_samples

from utility_sim import toy_sim  # <-- your function lives here


torch.set_default_dtype(torch.double)
device = torch.device("cpu")


def eval_objective(X: torch.Tensor) -> torch.Tensor:
    """
    Evaluate toy_sim on a batch of points.

    Parameters
    ----------
    X : (n, d) tensor in [0,1]^d

    Returns
    -------
    Y : (n, 1) tensor of final_value (to be MAXIMIZED)
    """
    X_np = X.detach().cpu().numpy()
    vals = []
    for row in X_np:
        # toy_sim expected to take a list/tuple of floats in [0,1]
        v = toy_sim(list(row))  # returns scalar final_value
        vals.append(v)
    Y = torch.tensor(vals, dtype=torch.double).unsqueeze(-1)
    return Y


def generate_initial_data(n_init: int = 32, d: int = 10):
    bounds = torch.stack(
        [torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)]
    )
    X_init = draw_sobol_samples(bounds=bounds, n=1, q=n_init).squeeze(0)
    Y_init = eval_objective(X_init)
    return X_init, Y_init


def fit_saas_model(X: torch.Tensor, Y: torch.Tensor):
    """
    Fit a SAAS fully Bayesian GP model to (X, Y).
    Returns model and normalization stats for Y.
    """
    Y_mean = Y.mean()
    Y_std = Y.std() if Y.std() > 0 else torch.tensor(1.0, dtype=torch.double)
    Y_norm = (Y - Y_mean) / Y_std

    model = SaasFullyBayesianSingleTaskGP(X, Y_norm)
    fit_fully_bayesian_model_nuts(
        model,
        num_samples=256,
        warmup_steps=512,
        thinning=16,
        disable_progbar=True,
    )
    return model, Y_mean, Y_std


def get_acquisition_function(model, X, Y, Y_mean, Y_std):
    best_f = (Y.max() - Y_mean) / Y_std
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
    qEI = qLogExpectedImprovement(
        model=model,
        best_f=best_f.item(),
        sampler=sampler,
    )
    return qEI


def optimize_acquisition(
    qEI,
    d: int = 10,
    q: int = 4,
    exploration_fraction: float = 0.2,
):
    bounds = torch.stack(
        [torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)]
    )
    exploration_fraction = min(max(exploration_fraction, 0.0), 1.0)
    n_random = min(
        q,
        max(1 if exploration_fraction > 0 else 0, int(q * exploration_fraction)),
    )
    n_model = q - n_random

    candidates = []
    if n_model > 0:
        exploit_X, _ = optimize_acqf(
            acq_function=qEI,
            bounds=bounds,
            q=n_model,
            num_restarts=20,
            raw_samples=1024,
            options={"maxiter": 200},
        )
        candidates.append(exploit_X)

    if n_random > 0:
        rand_X = draw_sobol_samples(bounds=bounds, n=1, q=n_random).squeeze(0)
        candidates.append(rand_X)

    new_X = torch.cat(candidates, dim=0) if len(candidates) > 1 else candidates[0]
    perm = torch.randperm(q, device=new_X.device)
    return new_X[perm]


def saasbo_optimize(
    n_init: int = 32,
    n_batches: int = 10,
    batch_size: int = 5,
    d: int = 10,
):
    X_train, Y_train = generate_initial_data(n_init=n_init, d=d)
    best_vals = []
    exploration_fraction = 0.2
    stagnation_counter = 0
    improvement_tol = 1e-4

    curr_best, _ = torch.max(Y_train, dim=0)
    best_vals.append(curr_best.item())
    print(f"[0] best = {curr_best.item():.4f}")
    prev_best = curr_best.item()

    for t in range(1, n_batches + 1):
        model, Y_mean, Y_std = fit_saas_model(X_train, Y_train)
        qEI = get_acquisition_function(model, X_train, Y_train, Y_mean, Y_std)

        X_new = optimize_acquisition(
            qEI,
            d=d,
            q=batch_size,
            exploration_fraction=exploration_fraction,
        )
        Y_new = eval_objective(X_new)

        X_train = torch.cat([X_train, X_new], dim=0)
        Y_train = torch.cat([Y_train, Y_new], dim=0)

        curr_best, idx = torch.max(Y_train, dim=0)
        best_vals.append(curr_best.item())
        batch_best = torch.max(Y_new).item()
        print(
            f"[{t}] best = {curr_best.item():.4f} "
            f"(batch max = {batch_best:.4f}, explore = {exploration_fraction:.2f})"
        )

        if curr_best.item() > prev_best + improvement_tol:
            stagnation_counter = 0
            exploration_fraction = max(0.1, exploration_fraction * 0.7)
        else:
            stagnation_counter += 1
            if stagnation_counter >= 2:
                exploration_fraction = min(0.8, exploration_fraction + 0.15)
        prev_best = curr_best.item()

    best_val, best_idx = torch.max(Y_train, dim=0)
    best_x = X_train[best_idx]
    return best_x, best_val.item(), X_train, Y_train, best_vals


def plot_best_values(best_vals, d: int = 10, save_path: str | None = None, show: bool = True):
    iters = list(range(len(best_vals)))
    plt.figure(figsize=(8, 4))
    plt.plot(iters, best_vals, marker="o")
    plt.xlabel("BO iteration")
    plt.ylabel("Best final_value so far")
    plt.title(f"Sparse BO (SAAS) – best objective vs iteration (d={d})")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    elif show:
        plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run sparse BO on toy_sim.")
    parser.add_argument("--dim", type=int, default=10, help="Dimensionality of the search space.")
    parser.add_argument("--n-init", type=int, default=32, help="Initial Sobol samples.")
    parser.add_argument("--n-batches", type=int, default=10, help="Number of BO batches.")
    parser.add_argument("--batch-size", type=int, default=5, help="Queries per batch.")
    parser.add_argument("--save-plot", action="store_true", help="Save plot to PNG instead of showing it.")
    args = parser.parse_args()

    best_x, best_val, X_data, Y_data, best_vals = saasbo_optimize(
        d=args.dim,
        n_init=args.n_init,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
    )
    print("\nFinal best value:", best_val)
    print("Best params:", best_x.tolist())
    save_path = f"sparse_bo_d{args.dim}.png" if args.save_plot else None
    plot_best_values(best_vals, d=args.dim, save_path=save_path, show=not args.save_plot)
    if save_path:
        print(f"Saved plot to {save_path}")
