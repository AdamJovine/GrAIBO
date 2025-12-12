# Auto-generated manually to match computation_tree_10.json; do not edit by hand.
# num_params = 10

def evaluate(params):
    """Evaluate the computation tree with 10 parameters."""
    p = list(params)
    if len(p) < 10:
        raise ValueError(f"Expected at least 10 parameters, got {len(p)}.")

    def _mod(a, b):
        if b == 0:
            return 0.0
        return a % b

    t0 = p[0] + p[1]
    t1 = p[2] - p[3]
    t2 = t0 * t1
    t3 = 1.0 + p[5]
    t4 = _mod(p[4], t3)
    t5 = p[7] + (p[8] + p[9])
    t6 = p[6] * t5
    t7 = t4 + t6
    t8 = t2 + t7
    return t8


if __name__ == "__main__":
    sample = [0.5 for _ in range(10)]
    print(evaluate(sample))
