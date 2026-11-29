"""Stage 4: train-side augmentation — per-image transforms, Mixup/CutMix and the loss they need.

Everything here is configured by the ``aug:`` section (`pcbi.train.config.AugConfig`). A config
without it trains exactly as before: the train split goes through the eval pipeline and the loss
is `pcbi.train.imbalance.build_criterion`'s.

**Train side only.** Validation keeps the deterministic eval transform and the hard-label,
unsmoothed criterion, so a val loss or score stays comparable with every run recorded before.

**Per-image** — `build_train_transform` uses `timm.data.create_transform`, with mean, std and
interpolation taken from the backbone's ``data_cfg`` (as Stage 1's eval transform does). timm's
defaults are tuned for ImageNet photos and are wrong for a tight, square crop of one solder joint,
so every one is set explicitly: crop ``scale`` (default 0.08-1.0 would often crop the joint away),
aspect ``ratio`` (default 3/4-4/3 would distort a joint's shape, which carries class signal),
colour jitter (timm adds 0.4 whenever no RandAugment string is given; off here) and random erasing
(off).

**Restricting RandAugment's ops** (``aug.rand_ops``). `create_transform` has no argument for the
op list, so when one is given the same pipeline is built by hand from timm's own pieces, in the
order `transforms_imagenet_train` uses (crop, flips, RandAugment, ToTensor, Normalize) and with the
hparams it would pass (translate from the image size, fill colour from the model's mean,
interpolation from ``data_cfg``). Only the RandAugment op list differs. Once a list is given timm
ignores the string's ``inc`` flag, so an ``inc1`` recipe lists the ``*Increasing`` op names.

**Per-batch** — Mixup / CutMix blend pairs of samples *and their labels*, so they run in the
training step on whole batches (`train_one_epoch(mixup_fn=...)`), and the targets become soft
``(B, num_classes)`` rows. timm's `SoftTargetCrossEntropy` takes such targets but no class weights.

**Class weights with soft targets.** Stage 3 kept ``class_weighted_loss``, so
`WeightedSoftTargetCrossEntropy` carries the weights through: each sample's weight is its class
weights blended by its own target, ``w_i = sum_c y_ic * w_c``, and the loss is the weighted mean
``sum_i w_i * ce_i / sum_i w_i``. That is exactly how `nn.CrossEntropyLoss(weight=w)` normalises,
so with one-hot targets the two are identical, and a 70/30 mix of two classes is weighted 70/30
between their weights.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pcbi.data import transforms as transforms_mod
from pcbi.train.config import AugConfig, TrainConfig

NUM_CLASSES = 4

MixupFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def build_train_transform(cfg: TrainConfig, data_cfg: dict[str, Any]) -> Callable:
    """The train-split pipeline: PIL in, normalized float32 ``(3, H, W)`` tensor out.

    Without ``aug:`` it is the Stage 2 one (the eval pipeline); with it, a timm pipeline of
    random-resized crop, flips and optional RandAugment, then ToTensor + Normalize.
    """
    if cfg.aug is None:
        return transforms_mod.build_train_transform(data_cfg)
    if cfg.aug.rand_ops is not None:
        return _train_transform_with_ops(cfg.aug, data_cfg)

    from timm.data import create_transform

    aug = cfg.aug
    return create_transform(
        input_size=data_cfg["input_size"],
        is_training=True,
        scale=tuple(aug.scale),
        ratio=tuple(aug.ratio),
        hflip=aug.hflip,
        vflip=aug.vflip,
        color_jitter=None,
        auto_augment=aug.rand_augment,
        re_prob=0.0,
        interpolation=data_cfg.get("interpolation") or transforms_mod.DEFAULT_INTERPOLATION,
        mean=tuple(data_cfg["mean"]),
        std=tuple(data_cfg["std"]),
    )


def _train_transform_with_ops(aug: AugConfig, data_cfg: dict[str, Any]) -> Callable:
    """`create_transform`'s train pipeline, built by hand so RandAugment gets ``aug.rand_ops``.

    Mirrors timm 1.0.29 `transforms_imagenet_train` with ``color_jitter=None`` and ``re_prob=0``;
    `tests/test_augment.py` checks the repr matches `create_transform` for timm's full op list.
    """
    from timm.data.auto_augment import rand_augment_transform
    from timm.data.transforms import (
        MaybeToTensor,
        RandomResizedCropAndInterpolation,
        str_to_pil_interp,
    )
    from torchvision import transforms as tv_transforms

    img_size = tuple(data_cfg["input_size"][-2:])
    interpolation = data_cfg.get("interpolation") or transforms_mod.DEFAULT_INTERPOLATION
    mean, std = tuple(data_cfg["mean"]), tuple(data_cfg["std"])

    steps: list[Callable] = [
        RandomResizedCropAndInterpolation(
            img_size, scale=tuple(aug.scale), ratio=tuple(aug.ratio), interpolation=interpolation
        )
    ]
    if aug.hflip > 0:
        steps.append(tv_transforms.RandomHorizontalFlip(p=aug.hflip))
    if aug.vflip > 0:
        steps.append(tv_transforms.RandomVerticalFlip(p=aug.vflip))
    aa_params: dict[str, Any] = {
        "translate_const": int(min(img_size) * 0.45),
        "img_mean": tuple(min(255, round(255 * x)) for x in mean),  # fill colour for geometry ops
    }
    if interpolation != "random":
        aa_params["interpolation"] = str_to_pil_interp(interpolation)
    steps.append(rand_augment_transform(aug.rand_augment, aa_params, transforms=list(aug.rand_ops)))
    steps += [
        MaybeToTensor(),
        tv_transforms.Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
    ]
    return tv_transforms.Compose(steps)


class WeightedSoftTargetCrossEntropy(nn.Module):
    """Cross-entropy against soft targets, with optional per-class weights.

    ``ce_i = -sum_c y_ic log p_ic``; ``w_i = sum_c y_ic w_c``; the loss is
    ``sum_i w_i ce_i / sum_i w_i``. With ``weight=None`` every ``w_i`` is 1 and this is timm's
    `SoftTargetCrossEntropy` (the plain mean); with one-hot targets it equals
    ``nn.CrossEntropyLoss(weight=weight)``.
    """

    def __init__(self, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        # float32 even under fp16 autocast: log-probabilities of rare classes underflow in fp16.
        per_sample = torch.sum(-target * F.log_softmax(logits.float(), dim=-1), dim=-1)
        if self.weight is None:
            return per_sample.mean()
        sample_weight = target @ self.weight.float()
        return (sample_weight * per_sample).sum() / sample_weight.sum()


class EvenMixup:
    """timm's `Mixup`, made safe for an odd batch size by dropping that batch's last sample.

    timm asserts an even batch (it pairs sample i with sample B-1-i). The train loader's last batch
    can be odd, as can an accumulation micro-batch, so rather than crash once per epoch the odd
    sample is left out of that one step. Returns ``(images, soft_targets)``.
    """

    def __init__(self, mixup: Any) -> None:
        self.mixup = mixup

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        if len(images) % 2:
            images, labels = images[:-1], labels[:-1]
        return self.mixup(images, labels)


def build_mixup_and_loss(
    cfg: TrainConfig, class_weight: torch.Tensor | None = None
) -> tuple[MixupFn | None, nn.Module]:
    """The batch mixer and the *training* loss for ``cfg.aug``.

    Args:
        cfg: a config with an ``aug:`` section.
        class_weight: per-class loss weights on the training device, or ``None``. Under
            ``imbalance.mode: class_weighted_loss`` this is ``build_criterion(...).weight``.

    Returns:
        ``(mixup_fn, criterion)``. With Mixup or CutMix on: an `EvenMixup` over timm's `Mixup`
        (which also applies the label smoothing to its soft targets) and a
        `WeightedSoftTargetCrossEntropy`. With both off: ``None`` and an
        ``nn.CrossEntropyLoss(weight=class_weight, label_smoothing=...)`` on hard labels.
    """
    if cfg.aug is None:
        raise ValueError("build_mixup_and_loss needs a config with an aug: section.")
    aug = cfg.aug
    if not aug.mixes:
        return None, nn.CrossEntropyLoss(weight=class_weight, label_smoothing=aug.label_smoothing)

    from timm.data import Mixup

    mixup = Mixup(
        mixup_alpha=aug.mixup_alpha,
        cutmix_alpha=aug.cutmix_alpha,
        prob=aug.mix_prob,
        switch_prob=aug.switch_prob,
        mode="batch",
        label_smoothing=aug.label_smoothing,
        num_classes=NUM_CLASSES,
    )
    return EvenMixup(mixup), WeightedSoftTargetCrossEntropy(class_weight)
