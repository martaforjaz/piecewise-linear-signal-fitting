"""Fit a softmax-gated mixture of lines with Levenberg–Marquardt."""

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate(x, parameters, segments, *, jacobian=True):
    slopes, offsets, gate_slopes, gate_offsets = np.split(
        parameters, [segments, 2 * segments, 3 * segments - 1])
    times = x[:, None]
    logits = np.column_stack((times * gate_slopes + gate_offsets, np.zeros(x.size)))
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    lines = times * slopes + offsets
    prediction = (weights * lines).sum(axis=1)
    if not jacobian:
        return prediction, weights, None
    gate_derivative = (weights * (lines - prediction[:, None]))[:, :-1]
    jacobian = np.column_stack((times * weights, weights, times * gate_derivative, gate_derivative))
    return prediction, weights, jacobian


def fit(x, y, initial, segments, max_iterations=5000, tolerance=1e-4):
    parameters = initial.copy()
    damping = 1.0
    history = []
    for _ in range(max_iterations):
        prediction, _, jacobian = evaluate(x, parameters, segments)
        residual = prediction - y
        objective = residual @ residual
        gradient = jacobian.T @ residual
        norm = np.linalg.norm(2 * gradient)
        history.append((float(objective), float(norm)))
        if norm <= tolerance:
            break
        hessian = jacobian.T @ jacobian
        diagonal = np.maximum(np.diag(hessian), 1e-12)
        step = np.linalg.solve(hessian + damping * np.diag(diagonal), -gradient)
        candidate = parameters + step
        updated_residual = evaluate(x, candidate, segments, jacobian=False)[0] - y
        if updated_residual @ updated_residual < objective:
            parameters = candidate
            damping = max(damping / 3, 1e-12)
        else:
            damping *= 3
            if damping > 1e16:
                break
    return parameters, np.asarray(history)


def example():
    """Return a synthetic four-regime signal with a fixed seed."""
    rng = np.random.default_rng(2026)
    x = np.linspace(-8, 8, 100)
    truth = np.array([1.4, -0.9, 1.8, -1.2, 10, 1, -4, 10, -9, -6, -3, -12, 0, 0])
    y = evaluate(x, truth, 4, jacobian=False)[0] + rng.normal(0, 0.22, x.size)
    initial = truth + rng.normal(0, 0.23, truth.size)
    return x, y, initial, 4


def render(x, y, params, history, segments, output):
    import matplotlib.pyplot as plt

    grid = np.linspace(x.min(), x.max(), 500)
    fitted, weights, _ = evaluate(grid, params, segments, jacobian=False)
    navy, plum, teal, clay = "#183653", "#6a476f", "#247d80", "#a65f49"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    axes[0, 0].scatter(x, y, s=11, color=navy, alpha=0.35, label="Observations")
    axes[0, 0].plot(grid, fitted, color=plum, label="Mixture fit")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set(xlabel="Time", ylabel="Signal")
    for i, color in enumerate((navy, plum, teal, clay)[:segments]):
        axes[0, 1].plot(grid, weights[:, i], color=color, label=f"Line {i + 1}")
    axes[0, 1].set(xlabel="Time", ylabel="Mixture weight")
    axes[0, 1].legend(frameon=False, ncol=2)
    for ax, values, name in zip(axes[1], history.T, ("Sum of squared errors", "Gradient norm")):
        ax.semilogy(np.maximum(values, np.finfo(float).tiny), color=teal)
        ax.set(xlabel="LM iteration", ylabel=name)
    for label, ax in zip("ABCD", axes.flat):
        ax.set_title(label, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    for suffix in ("svg", "pdf"):
        fig.savefig(output / f"fit-results.{suffix}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat", type=Path, help="Optional original course MAT file")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.mat:
        from scipy.io import loadmat

        data = loadmat(args.mat, squeeze_me=True)
        x, y = data["x"], data["y"]
        initial = np.concatenate([data[key] for key in ("s", "r", "u", "v")])
        segments = data["s"].size
    else:
        x, y, initial, segments = example()
    parameters, history = fit(x, y, initial, segments)
    predicted, _, jacobian = evaluate(x, parameters, segments)
    baseline = np.polyval(np.polyfit(x, y, 1), x)
    summary = {
        "observations": int(x.size),
        "iterations": len(history),
        "linear_baseline_rmse": float(np.sqrt(np.mean((baseline - y) ** 2))),
        "mixture_rmse": float(np.sqrt(np.mean((predicted - y) ** 2))),
        "gradient_norm": float(np.linalg.norm(2 * jacobian.T @ (predicted - y))),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    render(x, y, parameters, history, segments, args.output)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
