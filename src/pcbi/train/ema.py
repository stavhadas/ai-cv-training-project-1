"""Stage 4: an exponential moving average (EMA) of the weights, via timm's `ModelEmaV3`.

After every optimizer step the EMA copy moves a fraction ``1 - decay`` of the way towards the live
weights. With ``train.ema_decay: 0.98`` and about 7 optimizer steps per epoch, it averages roughly
the last 50 steps (~7 epochs), which smooths out the step-to-step noise a 238-crop training set
and Mixup produce. `pcbi train` validates both the live model and the EMA every epoch, and saves
the EMA's predictions, since those are the weights that would ship.

**Step counting.** `ModelEmaV3.update(model, step)` uses decay 0 (a plain copy) at ``step == 1``
and ``decay`` from step 2 on, so `step` must be the 1-based *global* optimizer-step count.
`train_one_epoch` hands its hook the 0-based step *within the epoch*; `EmaUpdater` adds the steps
of all earlier epochs, which the caller advances with each `TrainEpochResult.optimizer_steps`.

**What is averaged.** Parameters *and* buffers, so BatchNorm running statistics are averaged too.
The copy lives on the model's device and stays in eval mode. Under AMP, a step the GradScaler
skipped (inf/NaN gradients) still counts as an update, with unchanged weights.
"""

from __future__ import annotations

from torch import nn

from pcbi.train.config import TrainConfig


def build_ema(model: nn.Module, cfg: TrainConfig):
    """A `ModelEmaV3` over `model` (already on its device), or ``None`` when EMA is off."""
    if cfg.train.ema_decay is None:
        return None
    from timm.utils import ModelEmaV3

    return ModelEmaV3(model, decay=cfg.train.ema_decay)


class EmaUpdater:
    """The `on_optimizer_step` hook: one EMA update per optimizer step, at the global step.

    Call it with the within-epoch step (as `train_one_epoch` does); after each epoch, advance
    `start` by that epoch's ``optimizer_steps``.
    """

    def __init__(self, ema, model: nn.Module) -> None:
        self.ema = ema
        self.model = model
        self.start = 0  # optimizer steps taken in earlier epochs

    def __call__(self, opt_step_in_epoch: int) -> None:
        self.ema.update(self.model, step=self.start + opt_step_in_epoch + 1)

    def end_epoch(self, optimizer_steps: int) -> None:
        self.start += optimizer_steps
