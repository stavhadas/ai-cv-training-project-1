"""Stage 4: the optimizer and the learning-rate schedule.

Two recipes, picked by whether the config has an ``optim:`` section (see `pcbi.train.config`):

- **No ``optim:``** — the Stage 2 optimizer, unchanged: SGD with momentum 0.9 or Adam, at a constant
  LR. `build_scheduler` still returns a scheduler, but its multiplier is always 1.0, so the LR (and
  therefore every result) is identical to a Stage 2/3 run.
- **``optim:``** — AdamW built by `timm.optim.create_optimizer_v2`. Norms and biases (every 1-D
  parameter) get no weight decay, timm's default. With ``layer_decay`` set, each layer's LR is the
  base LR times ``layer_decay ** (distance from the head)``: the new head learns at the full LR,
  the pretrained stem barely moves (layer-wise LR decay, LLRD). The schedule is a linear warmup
  followed by a cosine decay to ``min_lr_ratio`` of the peak.

**Why LambdaLR.** It multiplies each param group's *own* starting LR by the same factor, so the
LLRD ratios between groups hold for the whole run. timm only *records* each group's scale as
``lr_scale`` (its own schedulers apply it; torch optimizers ignore it), so `build_optimizer`
applies it to ``lr`` itself before the scheduler captures the starting values.

**Steps, not epochs.** The scheduler is stepped once per *optimizer* step, so `steps_per_epoch`
counts optimizer steps: batches per epoch divided by ``accum_steps``, with or without a partial
last batch / accumulation group depending on ``drop_last``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from pcbi.train.config import TrainConfig

SGD_MOMENTUM = 0.9


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """The optimizer for `cfg`: Stage 2's SGD/Adam without ``optim:``, AdamW (+LLRD) with it."""
    if cfg.optim is None:
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=SGD_MOMENTUM)
        if cfg.optimizer == "adam":
            return torch.optim.Adam(model.parameters(), lr=cfg.lr)
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    from timm.optim import create_optimizer_v2

    optimizer = create_optimizer_v2(
        model,
        opt="adamw",
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
        layer_decay=cfg.optim.layer_decay,
    )
    for group in optimizer.param_groups:
        group["lr"] = cfg.optim.lr * group.get("lr_scale", 1.0)
    return optimizer


def warmup_cosine(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    """LR multiplier at optimizer step `step` (0-based) of `total_steps`.

    Linear warmup ``(step + 1) / warmup_steps`` (so step ``warmup_steps - 1`` is at 1.0), then a
    cosine from 1.0 down to exactly `min_ratio` at the last step, ``total_steps - 1``.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    t = min(max(t, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def steps_per_epoch(num_samples: int, micro_batch: int, accum_steps: int, drop_last: bool) -> int:
    """Optimizer steps in one epoch of `num_samples`, at `accum_steps` micro-batches per step.

    With `drop_last` the partial last batch and the partial last accumulation group are both
    dropped; without it each counts as one more.
    """
    if drop_last:
        return (num_samples // micro_batch) // accum_steps
    return math.ceil(math.ceil(num_samples / micro_batch) / accum_steps)


def schedule_steps(cfg: TrainConfig, steps_per_epoch: int) -> tuple[int, int]:
    """(warmup_steps, total_steps) in optimizer steps for `cfg`."""
    if cfg.optim is None:
        return 0, cfg.epochs * steps_per_epoch
    return cfg.optim.warmup_epochs * steps_per_epoch, cfg.optim.epochs * steps_per_epoch


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig, steps_per_epoch: int
) -> LambdaLR:
    """A per-optimizer-step LambdaLR; a constant 1.0 multiplier when `cfg` has no ``optim:``."""
    if cfg.optim is None:
        return LambdaLR(optimizer, lambda step: 1.0)
    warmup, total = schedule_steps(cfg, steps_per_epoch)
    min_ratio = cfg.optim.min_lr_ratio
    return LambdaLR(optimizer, lambda step: warmup_cosine(step, warmup, total, min_ratio))


def logged_groups(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    """Indices of the first, middle and last param groups: stem, mid-network and head under LLRD."""
    n = len(optimizer.param_groups)
    return {"first": 0, "mid": n // 2, "last": n - 1}


def lr_trace(
    model: nn.Module, cfg: TrainConfig, steps_per_epoch: int
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Step a fresh optimizer + scheduler through a whole run without training.

    Returns ``({group: [lr at step 0, 1, ...]}, {group: lr_scale})`` for the first, middle and last
    param groups. The optimizer is never stepped: only the scheduler is, which is all the LR
    depends on.
    """
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)
    _, total = schedule_steps(cfg, steps_per_epoch)
    groups = logged_groups(optimizer)
    trace: dict[str, list[float]] = {name: [] for name in groups}
    for _ in range(total):
        for name, i in groups.items():
            trace[name].append(optimizer.param_groups[i]["lr"])
        scheduler.step()
    scales = {name: optimizer.param_groups[i].get("lr_scale", 1.0) for name, i in groups.items()}
    return trace, scales


def save_lr_plot(
    trace: dict[str, list[float]],
    scales: dict[str, float],
    warmup_steps: int,
    path: Path,
    title: str,
) -> None:
    """LR vs. optimizer step, one line per param group, log y-axis."""
    import matplotlib

    matplotlib.use("Agg")  # no display on Kaggle or CI; must precede pyplot's import
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, lrs in trace.items():
        ax.plot(range(len(lrs)), lrs, label=f"group {name} (lr_scale {scales[name]:.3g})")
    if warmup_steps:
        ax.axvline(warmup_steps, color="grey", linestyle=":", linewidth=1, label="end of warmup")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("learning rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
