"""Results of a run from its ``history.jsonl`` (works for a finished run or after a reconnect)."""

from __future__ import annotations

from pathlib import Path

from .checkpoints import load_history

# Validation metrics worth plotting, per task (whichever the history has).
PLOT_METRICS = ("acc@1", "mrr", "mrr@10", "recall@10", "hier_f1@1", "top1_ancestor", "p_yes_gold", "p_yes_neg")


def best_and_baseline(run_dir: str | Path, select_metric: str) -> tuple[dict | None, dict | None]:
    """(the step-0 validation line, the best validation line by ``select_metric``)."""
    _, val = load_history(run_dir)
    if not val:
        return None, None
    baseline = next((v for v in val if v["step"] == 0), None)
    trained = [v for v in val if v["step"] > 0] or val
    return baseline, max(trained, key=lambda v: v[select_metric])


def summary_table(run_dir: str | Path, select_metric: str, metrics: tuple[str, ...] = PLOT_METRICS) -> str:
    """Baseline vs best validation metrics as a text table."""
    base, best = best_and_baseline(run_dir, select_metric)
    if best is None:
        return "no validation yet"
    keys = [k for k in (select_metric, *metrics) if k in best]
    keys = list(dict.fromkeys(keys))
    lines = [f"{'metric':<16}{'baseline':>10}{'best':>10}{'change':>10}   (best = step {best['step']})"]
    for k in keys:
        b = base.get(k) if base else None
        lines.append(f"{k:<16}{'' if b is None else f'{b:.3f}':>10}{best[k]:>10.3f}"
                     f"{'' if b is None else f'{best[k] - b:+.3f}':>10}")
    return "\n".join(lines)


def plot_history(run_dir: str | Path, select_metric: str = "acc@1", metrics: tuple[str, ...] = PLOT_METRICS,
                 save: str | Path | None = None):
    """Three panels: training loss, learning rate, validation metrics (best step marked).
    Returns the matplotlib figure; ``save`` also writes it to a file."""
    import matplotlib.pyplot as plt

    train, val = load_history(run_dir)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    if train:
        steps = [r["step"] for r in train]
        axes[0].plot(steps, [r["loss"] for r in train], lw=1)
        for part in ("listwise", "pointwise"):
            if part in train[0]:
                axes[0].plot(steps, [r[part] for r in train], lw=0.8, alpha=0.7, label=part)
        if "listwise" in train[0]:
            axes[0].legend()
        if "lr" in train[0]:
            axes[1].plot(steps, [r["lr"] for r in train], lw=1)
    axes[0].set(title="training loss", xlabel="step")
    axes[1].set(title="learning rate", xlabel="step")
    if val:
        vs = [v["step"] for v in val]
        for k in (m for m in dict.fromkeys((select_metric, *metrics)) if m in val[0]):
            axes[2].plot(vs, [v[k] for v in val], marker="o", ms=3, lw=1.5 if k == select_metric else 1,
                         label=k)
        _, best = best_and_baseline(run_dir, select_metric)
        axes[2].axvline(best["step"], color="grey", ls="--", lw=1)
        axes[2].legend(fontsize=8)
    axes[2].set(title=f"validation (best {select_metric} dashed)", xlabel="step")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    return fig
