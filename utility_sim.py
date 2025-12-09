import math
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch

DEFAULT_NUM_PARAMS = 10
_SPEC_CACHE: Dict[int, Dict[str, torch.Tensor]] = {}
_BASE_SEED = 12345
_SPEC_LOG_PATH = Path(__file__).with_name("utility_spec_log.txt")


def _get_generator(num_params: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_BASE_SEED + 31817 * num_params)
    return gen


def _generate_cross_pairs(
    num_params: int, num_pairs: int, gen: torch.Generator
) -> torch.Tensor:
    pairs = []
    attempts = 0
    while len(pairs) < num_pairs and attempts < num_pairs * 5:
        idx = torch.randint(0, num_params, (2,), generator=gen)
        if idx[0] == idx[1]:
            attempts += 1
            continue
        pairs.append(idx.tolist())
    if not pairs:
        return torch.zeros(0, 2, dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long)


def _generate_function_spec(num_params: int) -> Dict[str, torch.Tensor]:
    gen = _get_generator(num_params)

    weights_power = 0.4 + 1.2 * torch.rand(num_params, dtype=torch.double, generator=gen)
    alpha = 0.5 + 1.5 * torch.rand(num_params, dtype=torch.double, generator=gen)

    weights_inverse = 0.3 + torch.rand(num_params, dtype=torch.double, generator=gen)
    beta = 0.5 + 1.5 * torch.rand(num_params, dtype=torch.double, generator=gen)

    weights_trig = 0.2 + torch.rand(num_params, dtype=torch.double, generator=gen)
    freq_choices = torch.tensor([1.0, 3.0, 5.0], dtype=torch.double)
    freq_idx = torch.randint(0, len(freq_choices), (num_params,), generator=gen)
    odd_freqs = freq_choices[freq_idx]

    num_pairs = max(1, num_params // 3)
    cross_pairs = _generate_cross_pairs(num_params, num_pairs, gen)
    if cross_pairs.numel() > 0:
        weights_cross = 0.2 + torch.rand(
            cross_pairs.shape[0], dtype=torch.double, generator=gen
        )
        gamma = 0.5 + 1.5 * torch.rand(
            cross_pairs.shape[0], dtype=torch.double, generator=gen
        )
    else:
        weights_cross = torch.zeros(0, dtype=torch.double)
        gamma = torch.zeros(0, dtype=torch.double)

    total_weight = (
        weights_power.sum()
        + weights_inverse.sum()
        + weights_trig.sum()
        + weights_cross.sum()
    )

    spec = {
        "num_params": num_params,
        "w_power": weights_power,
        "alpha": alpha,
        "w_inverse": weights_inverse,
        "beta": beta,
        "w_trig": weights_trig,
        "odd_freqs": odd_freqs,
        "w_cross": weights_cross,
        "gamma": gamma,
        "cross_pairs": cross_pairs,
        "total_weight": total_weight,
    }
    _log_spec_to_disk(spec)
    return spec


def _get_function_spec(num_params: int) -> Dict[str, torch.Tensor]:
    if num_params not in _SPEC_CACHE:
        _SPEC_CACHE[num_params] = _generate_function_spec(num_params)
    return _SPEC_CACHE[num_params]


def _format_tensor(tensor: torch.Tensor) -> str:
    if tensor.numel() == 0:
        return "[]"
    values = ", ".join(f"{float(v):.6f}" for v in tensor.view(-1).tolist())
    return f"[{values}]"


def _log_spec_to_disk(spec: Dict[str, torch.Tensor]) -> None:
    """
    Persist the randomly sampled specification so every run has traceability.
    """
    lines = [
        "=" * 72,
        f"Timestamp: {datetime.utcnow().isoformat()}Z",
        f"num_params: {spec['num_params']}",
        f"total_weight: {float(spec['total_weight']):.6f}",
        f"w_power: {_format_tensor(spec['w_power'])}",
        f"alpha: {_format_tensor(spec['alpha'])}",
        f"w_inverse: {_format_tensor(spec['w_inverse'])}",
        f"beta: {_format_tensor(spec['beta'])}",
        f"w_trig: {_format_tensor(spec['w_trig'])}",
        f"odd_freqs: {_format_tensor(spec['odd_freqs'])}",
    ]

    if spec["cross_pairs"].numel() > 0:
        lines.append("cross_terms:")
        for idx, (i, j) in enumerate(spec["cross_pairs"].tolist()):
            w = float(spec["w_cross"][idx])
            g = float(spec["gamma"][idx])
            lines.append(
                f"  pair {idx:02d}: (i={i}, j={j}), weight={w:.6f}, gamma={g:.6f}"
            )
    else:
        lines.append("cross_terms: []")

    with _SPEC_LOG_PATH.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def _power_component(params: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.dot(spec["w_power"], torch.pow(params, spec["alpha"]))


def _inverse_component(params: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.dot(
        spec["w_inverse"],
        1.0 - torch.pow(1.0 - params, spec["beta"]),
    )


def _trig_component(params: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    trig_term = 0.5 * (1.0 - torch.cos(math.pi * spec["odd_freqs"] * params))
    return torch.dot(spec["w_trig"], trig_term)


def _cross_component(params: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    if spec["cross_pairs"].numel() == 0:
        return torch.tensor(0.0, dtype=torch.double)
    terms = []
    for idx, (i, j) in enumerate(spec["cross_pairs"]):
        prod = (params[i] * params[j]).clamp(min=0.0, max=1.0)
        terms.append(spec["w_cross"][idx] * torch.pow(prod, spec["gamma"][idx]))
    return torch.stack(terms).sum()


def _normalize(raw_value: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    if spec["total_weight"] <= 1e-9:
        return torch.tensor(0.0, dtype=torch.double)
    normalized = raw_value / spec["total_weight"]
    return normalized.clamp(0.0, 1.0) * 10.0


def toy_sim(
    params,
    num_params: int | None = None,
    return_intermediates: bool = False,
):
    """
    Random nonlinear simulator whose output is normalized to the [0, 10] range.

    Args:
        params: Iterable of floats in [0, 1].
        num_params: Optional explicit number of parameters. Defaults to len(params).
        return_intermediates: If True, returns contributions of each component.
    """
    values = list(params)
    if num_params is None:
        num_params = len(values)
    if len(values) != num_params:
        raise ValueError(
            f"Expected {num_params} parameters, received {len(values)}."
        )

    spec = _get_function_spec(num_params)
    param_tensor = torch.tensor(values, dtype=torch.double).clamp(0.0, 1.0)

    comp_power = _power_component(param_tensor, spec)
    comp_inverse = _inverse_component(param_tensor, spec)
    comp_trig = _trig_component(param_tensor, spec)
    comp_cross = _cross_component(param_tensor, spec)

    raw_value = comp_power + comp_inverse + comp_trig + comp_cross
    normalized_value = _normalize(raw_value, spec)
    result = normalized_value.item()

    if not return_intermediates:
        return result

    return result, {
        "power_component": comp_power.item(),
        "inverse_component": comp_inverse.item(),
        "trig_component": comp_trig.item(),
        "cross_component": comp_cross.item(),
        "raw_value": raw_value.item(),
        "normalized_value": result,
    }
