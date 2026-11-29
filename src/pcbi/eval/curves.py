"""Stage 4: `pcbi compare-curves` — overlay logged per-epoch curves from a few W&B runs.

Every curve `pcbi train` logs under ``train/*``, ``val/*`` and ``val_ema/*`` is logged once per
epoch in the same call as ``epoch`` (see `pcbi.train.run`), so each one is read back as
``(epoch, value)`` pairs with `Run.scan_history`. The plot has one panel per key and one colour
per run, the same colour in every panel, so ``val/loss`` against ``val_ema/loss`` for the same run
sits side by side.

A run that never logged a key (``val_ema/*`` with the EMA off) simply has no line in that panel;
`Curve.missing` lists those so the caller can say so.

Train and val losses do not share a scale under Mixup: the train loss is the soft-target
cross-entropy of mixed images with smoothed labels, the val loss the hard-label one of clean crops.
The plot says so in a footnote when both kinds are on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_KEYS = ("val/loss", "val_ema/loss", "train/loss")
DEFAULT_OUT_DIR = Path("reports/curves")


@dataclass(frozen=True)
class Curve:
    run_id: str
    label: str  # legend text: "<run id> · <group> · <short name>"
    # key -> (epochs, values)
    series: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)
    missing: tuple[str, ...] = ()


def fetch_curves(
    run_ids: list[str], keys: list[str], project: str, entity: str | None
) -> list[Curve]:
    """Read each run's per-epoch history for `keys` from W&B.

    Raises:
        ValueError: a run id does not exist in ``entity/project``.
    """
    import wandb
    from pcbi.eval.summarize import option_of, row_label

    api = wandb.Api()
    entity = entity or api.default_entity
    curves = []
    for run_id in run_ids:
        try:
            run = api.run(f"{entity}/{project}/{run_id}")
        except Exception as exc:  # noqa: BLE001 - wandb raises a bare CommError for a missing run
            raise ValueError(f"No run {run_id!r} in {entity}/{project}: {exc}") from exc
        series, missing = {}, []
        for key in keys:
            rows = [
                r
                for r in run.scan_history(keys=["epoch", key])
                if r.get(key) is not None and r.get("epoch") is not None
            ]
            if rows:
                series[key] = ([float(r["epoch"]) for r in rows], [float(r[key]) for r in rows])
            else:
                missing.append(key)
        label = f"{run_id} · {row_label(run.group or '', option_of(dict(run.config)))}"
        curves.append(Curve(run_id, label, series, tuple(missing)))
    return curves


def default_out(run_ids: list[str]) -> Path:
    return DEFAULT_OUT_DIR / f"{'_'.join(run_ids)}.png"


def plot_curves(curves: list[Curve], keys: list[str], out: Path) -> Path:
    """One panel per key, one line per run; writes `out` and returns it.

    Raises:
        ValueError: no run has any of `keys`.
    """
    if not any(key in c.series for c in curves for key in keys):
        raise ValueError(f"None of the runs logged any of: {', '.join(keys)}.")

    import matplotlib

    matplotlib.use("Agg")  # no display on Kaggle or CI; must precede pyplot's import
    import matplotlib.pyplot as plt

    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        1, len(keys), figsize=(5 * len(keys), 4), sharex=True, squeeze=False
    )
    for ax, key in zip(axes[0], keys, strict=True):
        for i, curve in enumerate(curves):
            if key in curve.series:
                x, y = curve.series[key]
                ax.plot(x, y, marker=".", color=colours[i % len(colours)], label=curve.label)
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)

    handles, labels = [], []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    mixes_scales = any(k.startswith("train/") and k.endswith("loss") for k in keys) and any(
        k.startswith(("val/", "val_ema/")) and k.endswith("loss") for k in keys
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05 if mixes_scales else 0.0),
        ncol=min(len(labels), 3),
        fontsize="small",
    )
    bottom = 0.08 + 0.05 * ((len(labels) + 2) // 3)
    if mixes_scales:
        fig.text(
            0.5,
            0.01,
            "train/loss under Mixup is soft-target CE on mixed, smoothed labels; "
            "it is not on the val losses' scale.",
            ha="center",
            fontsize="small",
            style="italic",
        )
        bottom += 0.04
    fig.tight_layout(rect=(0, bottom, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
