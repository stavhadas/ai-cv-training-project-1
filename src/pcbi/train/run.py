"""Stage 2: `pcbi train` — wire config, model, data, imbalance correction and the loop together.

Everything here is assembly. The pieces it joins each live in their own module and are tested there;
this one decides only the order they run in, what gets logged, and what is left on disk afterwards.

**Two debugging switches.**

- ``max_steps`` caps the number of optimizer steps across all epochs. The run still validates once
  when the budget runs out, so a three-step check exercises the whole path — data, loss, backward,
  val, the report and the plot — before a long Kaggle run is spent on it.
- ``overfit_batch`` trains repeatedly on the first N training crops and evaluates on *those same*
  crops instead of val. A healthy pipeline drives that loss towards 0 and that accuracy to 1.0; one
  that cannot memorise eight images has a bug, and no amount of tuning will find it.

**The end-of-run printouts are temporary.** A classification report and a confusion matrix, computed
from `validate`'s logits. Stage 3 builds the metrics the product actually needs.

A confusion matrix is a table of counts: row *i*, column *j* is how many crops of true class *i* the
model predicted as class *j*. The diagonal holds the correct predictions; every off-diagonal cell is
a specific kind of mistake (``insufficient`` called ``normal``, say), which is exactly what a single
accuracy number hides. A row normalised by its total is that class's recall; a column normalised by
its total is that prediction's precision.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from pcbi import smoke
from pcbi.data.augment import build_mixup_and_loss, build_train_transform
from pcbi.data.datasets import CLASS_ORDER, CropDataset, make_dataloader
from pcbi.data.transforms import build_eval_transform
from pcbi.eval.artifacts import ARTIFACT_TYPE, PREDS_FILE, artifact_name
from pcbi.eval.predictions import save_predictions
from pcbi.train.config import TrainConfig
from pcbi.train.ema import EmaUpdater, build_ema
from pcbi.train.imbalance import build_criterion, build_sampler, class_counts_from_manifest
from pcbi.train.loop import train_one_epoch, validate
from pcbi.train.models import build_model
from pcbi.train.optim import (
    SGD_MOMENTUM,
    build_optimizer,
    build_scheduler,
    logged_groups,
    schedule_steps,
    steps_per_epoch,
)
from pcbi.train.probe import apply_probe, set_probe_mode
from pcbi.train.seeding import make_generator, seed_everything

WANDB_GROUP = "s2_first"
DEFAULT_OUT_DIR = Path("outputs")
DEFAULT_META = Path("data/manifest_meta.json")
CHECKPOINT_FILE = "checkpoint.pt"
CHECKPOINT_TYPE = "model"  # W&B artifact type of the saved weights (Stage 6 times them)
# A linear probe trains one layer: a higher LR than fine-tuning, and no layer-wise decay.
PROBE_LR = 1e-3


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float((logits.argmax(axis=1) == labels).mean())


def split_hash(meta_path: Path = DEFAULT_META) -> str | None:
    """The frozen split's fingerprint, so a run records which split it was measured on."""
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")).get("split_hash")
    except (OSError, ValueError):
        return None


def format_confusion(matrix: np.ndarray) -> str:
    """The confusion matrix as a labelled text table: rows are true classes, columns predicted."""
    width = max(len(name) for name in CLASS_ORDER) + 2
    header = "true \\ pred".ljust(width) + "".join(name.rjust(width) for name in CLASS_ORDER)
    lines = [header]
    for name, row in zip(CLASS_ORDER, matrix, strict=True):
        lines.append(name.ljust(width) + "".join(str(int(v)).rjust(width) for v in row))
    return "\n".join(lines)


def save_confusion_plot(matrix: np.ndarray, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")  # no display on Kaggle or CI; must precede pyplot's import
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(matrix, display_labels=list(CLASS_ORDER)).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(logits: np.ndarray, labels: np.ndarray, run_dir: Path, eval_name: str) -> Path:
    """Print the per-class report and the confusion matrix; save them and the plot to `run_dir`."""
    from sklearn.metrics import classification_report, confusion_matrix

    preds = logits.argmax(axis=1)
    class_ids = list(range(len(CLASS_ORDER)))
    text = classification_report(
        labels, preds, labels=class_ids, target_names=list(CLASS_ORDER), digits=3, zero_division=0
    )
    matrix = confusion_matrix(labels, preds, labels=class_ids)
    table = format_confusion(matrix)

    print(f"\nclassification report ({eval_name}, {len(labels)} crops)\n{text}")
    print(f"confusion matrix ({eval_name})\n{table}\n")

    (run_dir / "classification_report.txt").write_text(
        f"{text}\n\nconfusion matrix\n{table}\n", encoding="utf-8"
    )
    plot_path = run_dir / "confusion_matrix.png"
    save_confusion_plot(matrix, plot_path, f"{eval_name}: {len(labels)} crops")
    return plot_path


def apply_probe_overrides(cfg: TrainConfig) -> TrainConfig:
    """With ``train.probe`` on: ``optim.lr = PROBE_LR`` and ``optim.layer_decay = None``."""
    if not cfg.train.probe:
        return cfg
    optim = dataclasses.replace(cfg.optim, lr=PROBE_LR, layer_decay=None)
    return dataclasses.replace(cfg, optim=optim)


def drop_frozen_params(optimizer: torch.optim.Optimizer) -> int:
    """Remove parameters with ``requires_grad=False`` from every group; returns how many went.

    timm's weight-decay grouping already skips them; this keeps the optimizer exact whatever
    path built it. Safe before the first step, while the optimizer holds no state.
    """
    removed = 0
    for group in optimizer.param_groups:
        kept = [p for p in group["params"] if p.requires_grad]
        removed += len(group["params"]) - len(kept)
        group["params"] = kept
    return removed


def save_checkpoint(
    model: torch.nn.Module, cfg: TrainConfig, data_config: dict, path: Path
) -> dict[str, Any]:
    """Save the weights with what is needed to rebuild the model; returns the metadata."""
    meta = {
        "model": cfg.model,
        "num_classes": len(CLASS_ORDER),
        "class_order": list(CLASS_ORDER),
        "input_size": list(data_config["input_size"]),
        "mean": list(data_config["mean"]),
        "std": list(data_config["std"]),
        "interpolation": data_config.get("interpolation"),
        "probe": cfg.train.probe,
    }
    torch.save({**meta, "state_dict": model.state_dict()}, path)
    return meta


def run_training(
    cfg: TrainConfig,
    manifest: Path,
    crops_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    use_wandb: bool = True,
    max_steps: int | None = None,
    overfit_batch: int | None = None,
    pretrained: bool = True,
    group: str = WANDB_GROUP,
    tags: list[str] | None = None,
    sweep: dict[str, str] | None = None,
    run_label: str | None = None,
    checkpoint: str | None = None,
) -> Path:
    """Train `cfg.model` on the train split, validating every epoch. Returns the run folder.

    Args:
        cfg: the loaded experiment config; `cfg.seed` seeds every RNG before anything random runs.
        manifest, crops_dir: where `pcbi make-crops` wrote its output (Kaggle mounts it elsewhere).
        out_dir: parent of the run folder.
        use_wandb: ``False`` disables W&B entirely; otherwise online with a key, offline without.
        max_steps: stop after this many optimizer steps in total, then validate once.
        overfit_batch: train and evaluate on the first N training crops only.
        pretrained: load ImageNet weights. Tests pass ``False`` so they need no network.
        group: the W&B run group, so repeated runs of one experiment overlay in one panel.
        tags: W&B tags for filtering runs later; ``overfit`` is added automatically with
            `overfit_batch`.
        sweep: the option this run is one value of, as dotted key -> value; logged to the W&B
            config so `pcbi summarize` can group runs by it.
        run_label: a name for this run's configuration (``"vit_s/ft"``), logged to the W&B
            config; `pcbi summarize` labels rows by it, and `pcbi bench` resumes by it.
        checkpoint: when set, save the final weights (the EMA's, if on) to ``checkpoint.pt`` in
            the run folder and log them as a W&B artifact of this name, type ``"model"``.
    """
    import wandb  # lazily, like smoke.py: `pcbi --help` must not pay for it

    probe = cfg.train.probe
    cfg = apply_probe_overrides(cfg)

    # First, before the model is built: the new head's random init must come from this seed.
    seed_everything(cfg.seed)
    device = pick_device()

    model, data_config = build_model(cfg.model, pretrained=pretrained)
    if cfg.input_size is not None:
        # Mean, std and interpolation stay the backbone's; only the size is fixed.
        data_config = {**data_config, "input_size": (3, cfg.input_size, cfg.input_size)}
    model.to(device)
    if probe:
        # Before the optimizer and the EMA exist: only the head is trainable from here on.
        apply_probe(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if overfit_batch is not None and cfg.aug is not None:
        # The overfit check is about memorising exact crops; augmentation would defeat it.
        print("--overfit-batch: ignoring aug: (no augmentation, no mixup, hard-label loss).")
        cfg = dataclasses.replace(cfg, aug=None)
    train_ds = CropDataset(manifest, crops_dir, "train", build_train_transform(cfg, data_config))
    imbalance_cfg = dataclasses.asdict(cfg.imbalance)
    counts = class_counts_from_manifest(train_ds.rows, split="train")
    # Validation always uses this one: hard labels, no smoothing, so val loss stays comparable.
    criterion = build_criterion(imbalance_cfg, counts, device)
    mixup_fn, train_criterion = None, criterion
    if cfg.aug is not None:
        mixup_fn, train_criterion = build_mixup_and_loss(cfg, criterion.weight)
    # Mixup/CutMix need full, even batches, so the partial last batch is dropped then (a different
    # ~6 crops each epoch, as the loader shuffles). Otherwise every train crop is seen every epoch.
    drop_last = cfg.aug is not None and cfg.aug.mixes

    loader_cfg: dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if overfit_batch is not None:
        # The same N crops, same order, every epoch — and evaluated on them too, not on val. Built
        # from the eval transform so "train" and "eval" see identical tensors once augmentation
        # lands in the train branch.
        subset = Subset(
            CropDataset(manifest, crops_dir, "train", build_eval_transform(data_config)),
            range(min(overfit_batch, len(train_ds))),
        )
        loader_cfg["batch_size"] = min(len(subset), cfg.batch_size)
        train_loader = make_dataloader(subset, loader_cfg, generator=make_generator(cfg.seed))
        eval_loader = make_dataloader(subset, loader_cfg, seed=cfg.seed)
        eval_name = f"overfit-{len(subset)}"
    else:
        sampler = build_sampler(imbalance_cfg, train_ds, counts)
        train_loader = make_dataloader(
            train_ds,
            loader_cfg,
            shuffle=sampler is None,
            sampler=sampler,
            generator=make_generator(cfg.seed),
            drop_last=drop_last,
        )
        val_ds = CropDataset(manifest, crops_dir, "val", build_eval_transform(data_config))
        eval_loader = make_dataloader(val_ds, loader_cfg, seed=cfg.seed)
        eval_name = "val"

    optimizer = build_optimizer(model, cfg)
    if probe:
        drop_frozen_params(optimizer)
    accum_steps = cfg.train.accum_steps
    # The loop follows the loader: with drop_last it also drops a partial last accumulation group.
    spe = steps_per_epoch(
        len(train_loader.dataset), train_loader.batch_size, accum_steps, drop_last
    )
    if spe == 0:
        raise ValueError(
            f"0 optimizer steps per epoch: {len(train_loader.dataset)} train crops cannot fill one "
            f"batch of {train_loader.batch_size} x accum {accum_steps} with drop_last."
        )
    scheduler = build_scheduler(optimizer, cfg, spe)
    warmup_steps, total_steps = schedule_steps(cfg, spe)
    amp = cfg.train.amp and device.type == "cuda"
    if cfg.train.amp and not amp:
        print("train.amp is on but there is no CUDA device; training in full precision.")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lr_groups = logged_groups(optimizer)
    # After the model is on its device and final: the EMA is a deep copy of it from here on.
    ema = build_ema(model, cfg)
    ema_updater = EmaUpdater(ema, model) if ema is not None else None

    run_config = {
        **dataclasses.asdict(cfg),
        "momentum": SGD_MOMENTUM if cfg.optim is None and cfg.optimizer == "sgd" else None,
        "amp_active": amp,
        "drop_last": drop_last,
        "preds_from": "ema" if ema is not None else "model",
        "steps_per_epoch": spe,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "max_steps": max_steps,
        "mode": "probe" if probe else "ft",
        "trainable_params": trainable_params,
        "overfit_batch": overfit_batch,
        "device": device.type,
        "split_hash": split_hash(),
        "class_counts_train": dict(zip(CLASS_ORDER, counts.tolist(), strict=True)),
    }
    if cfg.optim is not None:
        # Unused under optim: (AdamW, optim.lr); leaving them in would suggest SGD at 0.01.
        del run_config["optimizer"], run_config["lr"]
    if probe:
        run_config["probe_forced"] = {"optim.lr": PROBE_LR, "optim.layer_decay": None}
    if run_label:
        run_config["run_label"] = run_label
    if sweep:
        run_config["sweep"] = dict(sweep)
    run_tags = list(dict.fromkeys(tags or []))  # de-duplicated, order kept
    if overfit_batch is not None and "overfit" not in run_tags:
        run_tags.append("overfit")
    run = wandb.init(
        project=smoke.DEFAULT_PROJECT,
        group=group,
        job_type="train",
        mode=smoke.resolve_mode() if use_wandb else "disabled",
        config=run_config,
        tags=run_tags or None,
    )
    try:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = out_dir / (f"{stamp}_{run.id}" if use_wandb and run.id else stamp)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(run_config), encoding="utf-8")

        run.define_metric("epoch")
        run.define_metric("opt_step")
        run.define_metric("lr/*", step_metric="opt_step")
        run.define_metric("train/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("val_ema/*", step_metric="epoch")

        print(
            f"device {device.type} | train {len(train_loader.dataset)} | "
            f"{eval_name} {len(eval_loader.dataset)} | imbalance {cfg.imbalance.mode} | "
            f"{spe} optimizer steps/epoch, {total_steps} total, {warmup_steps} warmup | "
            f"amp {amp} | accum {accum_steps} | "
            f"{'probe' if probe else 'fine-tune'}, {trainable_params} trainable params"
        )
        run.log({"epoch": 0, "train/trainable_params": trainable_params})

        steps_done = 0  # the global optimizer step count

        def log_lr() -> None:
            # At opt_step k: the LR that (0-based) optimizer step k uses, as `pcbi lr-plot` shows.
            lrs = {f"lr/group_{n}": optimizer.param_groups[i]["lr"] for n, i in lr_groups.items()}
            run.log({"opt_step": steps_done, **lrs})

        def count_step(step: int, loss: float) -> None:
            nonlocal steps_done
            steps_done += 1  # the scheduler has already stepped: this is the next step's LR
            log_lr()

        log_lr()

        val = None
        for epoch in range(1, cfg.epochs + 1):
            loader = train_loader
            if max_steps is not None:
                # `train_one_epoch` takes any iterable, so the budget is enforced from out here.
                # It counts micro-batches, so the optimizer-step budget is scaled by accum_steps.
                loader = itertools.islice(train_loader, (max_steps - steps_done) * accum_steps)
            train = train_one_epoch(
                model,
                loader,
                optimizer,
                train_criterion,
                device,
                on_step=count_step,
                scheduler=scheduler,
                scaler=scaler,
                amp=amp,
                accum_steps=accum_steps,
                drop_last=drop_last,
                mixup_fn=mixup_fn,
                on_optimizer_step=ema_updater,
                on_train_mode=set_probe_mode if probe else None,
            )
            if ema_updater is not None:
                ema_updater.end_epoch(train.optimizer_steps)
            imgs_per_sec = train.samples_seen / train.seconds if train.seconds > 0 else 0.0

            val = validate(model, eval_loader, criterion, device)
            val_acc = accuracy(val.logits, val.labels)
            metrics = {
                "epoch": epoch,
                "train/loss": train.mean_loss,
                "train/imgs_per_sec": imgs_per_sec,
                "val/loss": val.mean_loss,
                "val/acc": val_acc,
            }
            ema_text = ""
            if ema is not None:
                val_ema = validate(ema.module, eval_loader, criterion, device)
                val_ema_acc = accuracy(val_ema.logits, val_ema.labels)
                metrics |= {"val_ema/loss": val_ema.mean_loss, "val_ema/acc": val_ema_acc}
                ema_text = f"ema loss {val_ema.mean_loss:.4f}  ema acc {val_ema_acc:.3f}  "
            print(
                f"epoch {epoch:>3}/{cfg.epochs}  train loss {train.mean_loss:.4f}  "
                f"{eval_name} loss {val.mean_loss:.4f}  {eval_name} acc {val_acc:.3f}  "
                f"{ema_text}({train.seconds:.1f}s, {imgs_per_sec:.0f} img/s)"
            )
            run.log(metrics)

            if max_steps is not None and steps_done >= max_steps:
                print(f"--max-steps {max_steps} reached; stopping after epoch {epoch}.")
                break

        # With EMA on, the EMA weights are the run's result: report and predictions both come from
        # them, so every file the run leaves describes the same weights.
        final = val_ema if ema is not None else val
        if ema is not None:
            eval_name = f"{eval_name}, EMA"
        plot_path = report(final.logits, final.labels, run_dir, eval_name)
        run.log({"val/confusion_matrix": wandb.Image(str(plot_path))})

        # Validation only. The test split is never evaluated here, so it cannot leak into choices
        # made from these files. An overfit run's "val" is its own training crops, so it has
        # nothing to save under that name.
        if overfit_batch is None:
            preds_path = run_dir / PREDS_FILE
            save_predictions(final, preds_path)
            print(f"wrote {preds_path}")
            if use_wandb:
                artifact = wandb.Artifact(artifact_name(run.id), type=ARTIFACT_TYPE)
                artifact.add_file(str(preds_path))
                run.log_artifact(artifact)

        if checkpoint:
            weights = ema.module if ema is not None else model
            ckpt_path = run_dir / CHECKPOINT_FILE
            meta = save_checkpoint(weights, cfg, data_config, ckpt_path)
            print(f"wrote {ckpt_path} ({'EMA' if ema is not None else 'model'} weights)")
            if use_wandb:
                artifact = wandb.Artifact(
                    checkpoint,
                    type=CHECKPOINT_TYPE,
                    metadata={
                        **meta,
                        "run_id": run.id,
                        "weights": "ema" if ema is not None else "model",
                    },
                )
                artifact.add_file(str(ckpt_path))
                run.log_artifact(artifact)
        return run_dir
    finally:
        run.finish()
