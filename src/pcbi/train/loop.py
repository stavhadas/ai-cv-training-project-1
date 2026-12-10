"""Stage 2: the training and validation loops — the code you will debug for the rest of the project.

Two functions, deliberately plain:

- `train_one_epoch` — one pass over the training loader, one optimizer step per batch (or per
  ``accum_steps`` batches, Stage 4).
- `validate` — one pass over the validation loader, no gradients, returning the logits for every
  sample so that metrics can be computed *outside* this module.

**What this module does not do.** It computes no metrics: not accuracy, not recall, not a confusion
matrix. `validate` hands back raw logits, labels and crop ids; Stage 3 builds the metrics the
product needs on top of them, and `pcbi train`'s end-of-run printouts are quick and temporary.

**Stage 4 additions, all off by default.** fp16 AMP, gradient accumulation, a per-optimizer-step LR
scheduler, an EMA hook and batch mixing (Mixup/CutMix). With the defaults the loop is the Stage 2
one: full precision, one step per batch, constant LR.

**Batch shape.** `CropDataset` yields `Sample(image, label, crop_id)` and the default collate turns
a batch into a `Sample` whose ``image`` is ``(B, 3, H, W)`` float32, ``label`` is ``(B,)`` int64,
and ``crop_id`` is a list of ``B`` strings. Move ``image`` and ``label`` to `device`; ``crop_id``
stays on the CPU, it is only a list of strings.

**Averaging.** Both functions report a mean loss that is weighted by batch size — see
`RunningMean` — because the last batch of an epoch is usually smaller than the rest and must not
count as much as a full one.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

# Called once per optimizer step with (step, loss): `step` counts from 0 within the epoch and
# `loss` is that batch's loss as a plain float. Used by `pcbi train` for `--max-steps` and for
# per-step logging; the loop itself needs nothing from it.
OnStep = Callable[[int, float], None]

# Called once per optimizer step with that step's within-epoch index, right after the weights (and
# the LR) have been updated and before the gradients are cleared: the hook for an EMA of the
# weights (Stage 4 Step 4).
OnOptimizerStep = Callable[[int], None]
# Called with the model right after `model.train()`; the linear probe uses it to put the frozen
# backbone back in eval mode (`pcbi.train.probe.set_probe_mode`).
OnTrainMode = Callable[[nn.Module], None]

# Mixes a batch and its labels (Mixup/CutMix): (images, labels) -> (images, soft targets).
MixupFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class RunningMean:
    """A mean over samples, fed one batch at a time.

    `update(value, n)` takes a batch's *mean* value and the number of samples `n` behind it, and
    weights the batch by `n`. That is what makes the final result the mean over **samples** rather
    than over batches: a last batch of 3 samples among batches of 32 pulls the average by 3
    samples' worth, not by 1/Nth of the epoch.

    It holds plain Python floats on purpose. Feed it ``loss.item()`` (or ``float(loss)``), never the
    loss *tensor* — a tensor would keep each step's autograd graph alive for the whole epoch.
    """

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int) -> None:
        """Add a batch whose mean is `value` and which contained `n` samples."""
        self.total += value * n
        self.count += n

    @property
    def mean(self) -> float:
        """The sample-weighted mean so far. Raises if nothing has been added yet."""
        if self.count == 0:
            raise ValueError("RunningMean has no samples; was the loader empty?")
        return self.total / self.count


@dataclass
class TrainEpochResult:
    mean_loss: float  # mean over samples, not over batches
    samples_seen: int  # how many training samples this epoch consumed
    seconds: float  # wall-clock time for the epoch
    optimizer_steps: int = 0  # optimizer steps taken this epoch (batches / accum_steps)


@dataclass
class ValResult:
    mean_loss: float  # mean over samples, not over batches
    logits: np.ndarray  # float32, shape (N, 4): one row per sample, in loader order
    labels: np.ndarray  # int64, shape (N,): the true class index of each row of `logits`
    crop_ids: list[str]  # length N: the crop each row came from, in the same order


def progress(loader: Iterable, desc: str) -> Iterator:
    """Wrap `loader` in a tqdm bar; iterate the result exactly as you would the loader.

    The bar clears itself when the epoch ends (``leave=False``) so a long run's log is one line per
    epoch rather than one per batch.
    """
    return tqdm(loader, desc=desc, leave=False)


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device | str,
    on_step: OnStep | None = None,
    *,
    scheduler: LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp: bool = False,
    accum_steps: int = 1,
    drop_last: bool = False,
    on_optimizer_step: OnOptimizerStep | None = None,
    mixup_fn: MixupFn | None = None,
    on_train_mode: OnTrainMode | None = None,
) -> TrainEpochResult:
    """Train `model` for one pass over `loader`: one optimizer step per `accum_steps` batches.

    With the defaults (no AMP, ``accum_steps=1``, no scheduler) this is exactly the Stage 2 loop:
    one optimizer step per batch, in full precision.

    - **Training mode** is set here, every epoch, because `validate` leaves the model in eval mode.
    - **AMP**: with ``amp=True`` the forward pass and the loss run under fp16 autocast (the T4 has
      no fast bf16) and the backward pass goes through `scaler`, which scales the loss so small fp16
      gradients do not underflow to zero, and skips a step whose gradients overflowed. AMP needs
      CUDA; on any other device it is switched off with a warning.
    - **Accumulation**: each micro-batch's loss is divided by `accum_steps` before ``backward``, so
      the gradients summed over `accum_steps` micro-batches equal those of one batch that size
      (for models without BatchNorm — BatchNorm normalises each micro-batch by its own statistics).
      Every `accum_steps` micro-batches: ``scaler.step``, ``scaler.update``, ``scheduler.step``,
      ``on_optimizer_step(step)`` (the EMA hook), then the gradients are cleared. A partial final
      group is stepped too, unless `drop_last`, in which case its gradients are discarded.
    - **Loss bookkeeping**: the running loss is sample-weighted (`RunningMean`) and uses the
      *undivided* loss, so it means the same thing whatever `accum_steps` is. ``.item()`` once per
      micro-batch; the loss tensor is never accumulated.
    - `on_step(step, loss)` is called after each optimizer step, `step` counting from 0 within this
      epoch and `loss` the mean of that step's micro-batch losses.

    Args:
        model: the network, already on `device`.
        loader: yields `Sample`-style batches (``image``, ``label``, ``crop_id``).
        optimizer: already built over the model's parameters.
        criterion: e.g. `nn.CrossEntropyLoss`, already on `device` if it carries a weight tensor.
        device: where the batches should go; must match where the model is.
        on_step: optional per-optimizer-step callback, see above.
        scheduler: stepped once per optimizer step, never per epoch or per micro-batch.
        scaler: a `torch.amp.GradScaler`; a disabled one is made when omitted (a plain step).
        amp: fp16 autocast for forward + loss.
        accum_steps: micro-batches per optimizer step.
        drop_last: discard a partial final accumulation group instead of stepping on it.
        on_optimizer_step: called with the within-epoch optimizer step after each step.
        mixup_fn: Mixup/CutMix over each (on-device) batch, ``(images, labels) -> (images,
            soft_targets)``; `criterion` must then accept soft targets. It may drop one sample
            from an odd-sized batch, which ``samples_seen`` reflects.
        on_train_mode: called with `model` right after ``model.train()``, e.g. to keep a frozen
            backbone's BatchNorm statistics and dropout in eval mode for a linear probe.

    Returns:
        `TrainEpochResult` — the sample-weighted ``mean_loss``, ``samples_seen``, ``seconds`` and
        ``optimizer_steps`` (optimizer steps taken; the caller keeps the global count).
    """
    device_type = torch.device(device).type
    if amp and device_type != "cuda":
        warnings.warn("AMP needs CUDA; training in full precision on this device.", stacklevel=2)
        amp = False
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

    model.train()
    if on_train_mode is not None:
        on_train_mode(model)
    optimizer.zero_grad(set_to_none=True)
    running_mean = RunningMean()
    opt_steps = 0
    group_losses: list[float] = []
    start_time = time.perf_counter()

    def optimizer_step() -> None:
        nonlocal opt_steps
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        if on_optimizer_step is not None:
            on_optimizer_step(opt_steps)
        optimizer.zero_grad(set_to_none=True)
        if on_step is not None:
            on_step(opt_steps, sum(group_losses) / len(group_losses))
        group_losses.clear()
        opt_steps += 1

    for image, label, _ in progress(loader, "train"):
        image, label = image.to(device), label.to(device)
        if mixup_fn is not None:
            image, label = mixup_fn(image, label)

        with torch.autocast(device_type, dtype=torch.float16, enabled=amp):  # amp => cuda
            logits = model(image)
            loss = criterion(logits, label)
        scaler.scale(loss / accum_steps).backward()

        loss_value = loss.item()
        running_mean.update(loss_value, label.shape[0])
        group_losses.append(loss_value)
        if len(group_losses) == accum_steps:
            optimizer_step()

    if group_losses:  # a partial final accumulation group
        if drop_last:
            optimizer.zero_grad(set_to_none=True)
            group_losses.clear()
        else:
            optimizer_step()

    return TrainEpochResult(
        mean_loss=running_mean.mean,
        samples_seen=running_mean.count,
        seconds=time.perf_counter() - start_time,
        optimizer_steps=opt_steps,
    )


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str,
) -> ValResult:
    """Evaluate `model` over `loader` without touching its weights, and return every logit.

    Iterate ``progress(loader, "val")`` rather than `loader` itself.

    What the body must do:

    - Put the model in **evaluation mode** (``model.eval()``) before the first batch, so dropout is
      off and batch-norm uses its running statistics instead of the batch's. This function does not
      put the model back in training mode; `train_one_epoch` does that for itself.
    - Run the whole pass under ``torch.inference_mode()``. No gradients are needed, so none are
      recorded: less memory, faster, and it makes it impossible to call ``backward`` by accident.
    - For each batch: move the images and labels to `device`, run the forward pass, compute the
      loss, and keep a **sample-weighted** running loss with `RunningMean` (the batch's loss
      weighted by its actual size, so a smaller final batch counts for what it contains).
    - Collect, for every batch, the logits, the labels and the crop ids — moved back to the CPU,
      as plain numpy / Python values, so nothing here stays tied to the GPU or the autograd graph.
    - Return the logits of **every** sample, **in loader order**: row ``i`` of ``logits``,
      ``labels[i]`` and ``crop_ids[i]`` all describe the same sample, and that sample is the
      ``i``-th one the loader yields. With an unshuffled loader that is dataset order, which is
      what makes two validation runs comparable row by row. Do not reorder, deduplicate or drop
      anything.
    - Compute no metric here — no accuracy, no argmax, no confusion matrix. Logits, not
      predictions.

    Args:
        model: the network, already on `device`.
        loader: yields `Sample`-style batches; it should not shuffle.
        criterion: the same kind of loss used for training, so the two curves are comparable.
        device: where the batches should go; must match where the model is.

    Returns:
        `ValResult` — the sample-weighted ``mean_loss``; ``logits`` as a float32 array of shape
        ``(N, num_classes)``; ``labels`` as an int64 array of shape ``(N,)``; and ``crop_ids`` as
        a list of ``N`` strings, all in loader order.
    """
    # === YOUR CODE: one evaluation pass: eval mode, weighted loss, collect logits ===
    running_mean = RunningMean()
    all_logits = []
    all_labels = []
    all_crop_ids = []
    model.eval()
    with torch.inference_mode():
      for image, label, crop_id in progress(loader, "val"):
          image, label = image.to(device), label.to(device)
          
          logits = model(image)  # Forward pass
          loss = criterion(logits, label)  # Compute loss
          
          running_mean.update(loss.item(), label.size(0))  # Update running mean loss
          
          # Collect logits, labels and crop_ids
          all_logits.append(logits.cpu().numpy())
          all_labels.append(label.cpu().numpy())
          all_crop_ids.extend(crop_id)
    return ValResult(
        mean_loss=running_mean.mean,
        logits=np.concatenate(all_logits, axis=0).astype(np.float32),
        labels=np.concatenate(all_labels, axis=0).astype(np.int64),
        crop_ids=all_crop_ids
    )

    # === END YOUR CODE ===
