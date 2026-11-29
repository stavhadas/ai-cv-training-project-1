"""Tests for `src/pcbi/data/augment.py`. CPU only, no network, small synthetic images."""

import random

import numpy as np
import pytest
import torch
from PIL import Image
from timm.loss import SoftTargetCrossEntropy
from torch import nn

from pcbi.data.augment import (
    EvenMixup,
    WeightedSoftTargetCrossEntropy,
    build_mixup_and_loss,
    build_train_transform,
)
from pcbi.data.transforms import build_eval_transform
from pcbi.train.config import AugConfig, TrainConfig

IMAGENET = {
    "input_size": (3, 32, 32),
    "mean": (0.485, 0.456, 0.406),
    "std": (0.229, 0.224, 0.225),
    "interpolation": "bicubic",
}
WEIGHTS = torch.tensor([1.0, 2.0, 3.0, 4.0])


def crop(seed: int = 0) -> Image.Image:
    """A non-uniform square RGB image, so crops and flips actually change the pixels."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))


def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


# --- build_train_transform ------------------------------------------------------------------------


def test_without_aug_the_train_transform_is_the_eval_pipeline():
    image = crop()
    train = build_train_transform(TrainConfig(), IMAGENET)(image)
    torch.testing.assert_close(train, build_eval_transform(IMAGENET)(image))


def test_with_aug_the_output_keeps_the_eval_contract_but_is_stochastic():
    aug = AugConfig(rand_augment="rand-m7-mstd0.5-inc1", scale=[0.5, 1.0], hflip=0.5)
    transform = build_train_transform(TrainConfig(aug=aug), IMAGENET)
    image = crop()
    seed_all()
    first, second = transform(image), transform(image)

    assert first.dtype == torch.float32
    assert first.shape == build_eval_transform(IMAGENET)(image).shape == (3, 32, 32)
    assert not torch.equal(first, second)
    # ...while the eval pipeline stays deterministic.
    eval_transform = build_eval_transform(IMAGENET)
    assert torch.equal(eval_transform(image), eval_transform(image))


def test_the_aug_transform_takes_mean_and_std_from_the_data_config():
    cfg = TrainConfig(aug=AugConfig())
    plain = {**IMAGENET, "mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}
    seed_all()
    unnormalised = build_train_transform(cfg, plain)(crop())
    seed_all()
    normalised = build_train_transform(cfg, IMAGENET)(crop())
    assert unnormalised.min() >= 0 and unnormalised.max() <= 1
    assert not torch.allclose(unnormalised, normalised)


# --- WeightedSoftTargetCrossEntropy --------------------------------------------------------------


def test_weighted_soft_ce_on_one_hot_targets_is_weighted_cross_entropy():
    logits = torch.randn(10, 4, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 3, 3])
    one_hot = nn.functional.one_hot(labels, 4).float()
    expected = nn.CrossEntropyLoss(weight=WEIGHTS)(logits, labels)
    actual = WeightedSoftTargetCrossEntropy(WEIGHTS)(logits, one_hot)
    torch.testing.assert_close(actual, expected)


def test_unweighted_soft_ce_is_timms_soft_target_cross_entropy():
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(6, 4, generator=generator)
    targets = torch.softmax(torch.randn(6, 4, generator=generator), dim=-1)
    torch.testing.assert_close(
        WeightedSoftTargetCrossEntropy()(logits, targets),
        SoftTargetCrossEntropy()(logits, targets),
    )


def test_a_mixed_target_is_weighted_by_its_blend_of_class_weights():
    # One mixed sample beside one pure sample: the mixed one counts 0.5*1 + 0.5*4 = 2.5 against the
    # pure class-1 sample's 2.
    logits = torch.zeros(2, 4)  # uniform predictions: every sample's CE is log(4)
    targets = torch.tensor([[0.5, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0]])
    loss = WeightedSoftTargetCrossEntropy(WEIGHTS)(logits, targets)
    torch.testing.assert_close(loss, torch.log(torch.tensor(4.0)))

    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]])
    per_sample = torch.sum(-targets * torch.log_softmax(logits, -1), -1)
    expected = (2.5 * per_sample[0] + 2.0 * per_sample[1]) / 4.5
    torch.testing.assert_close(WeightedSoftTargetCrossEntropy(WEIGHTS)(logits, targets), expected)


# --- build_mixup_and_loss -----------------------------------------------------------------------


def test_without_mixing_the_loss_is_hard_label_ce_with_smoothing_and_weights():
    cfg = TrainConfig(aug=AugConfig(label_smoothing=0.1))
    mixup_fn, criterion = build_mixup_and_loss(cfg, WEIGHTS)
    assert mixup_fn is None
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert criterion.label_smoothing == 0.1
    assert torch.equal(criterion.weight, WEIGHTS)


def test_with_mixup_targets_are_soft_rows_and_the_loss_takes_them():
    cfg = TrainConfig(aug=AugConfig(mixup_alpha=0.2, label_smoothing=0.1))
    mixup_fn, criterion = build_mixup_and_loss(cfg, WEIGHTS)
    assert isinstance(mixup_fn, EvenMixup)
    assert isinstance(criterion, WeightedSoftTargetCrossEntropy)

    seed_all()
    images, targets = mixup_fn(torch.randn(8, 3, 32, 32), torch.tensor([0, 1, 2, 3] * 2))
    assert images.shape == (8, 3, 32, 32)
    assert targets.shape == (8, 4)
    torch.testing.assert_close(targets.sum(dim=1), torch.ones(8))
    assert torch.isfinite(criterion(torch.randn(8, 4), targets))


def test_an_odd_batch_loses_one_sample_instead_of_crashing():
    mixup_fn, _ = build_mixup_and_loss(TrainConfig(aug=AugConfig(mixup_alpha=0.2)))
    images, targets = mixup_fn(torch.randn(7, 3, 32, 32), torch.arange(7) % 4)
    assert len(images) == len(targets) == 6


def test_build_mixup_and_loss_needs_an_aug_section():
    with pytest.raises(ValueError, match="aug"):
        build_mixup_and_loss(TrainConfig())


# --- aug.rand_ops: a restricted RandAugment op list ----------------------------------------------

RECIPE_OPS = [
    "AutoContrast",
    "Equalize",
    "Rotate",
    "ColorIncreasing",
    "ContrastIncreasing",
    "BrightnessIncreasing",
    "SharpnessIncreasing",
    "ShearX",
    "ShearY",
    "TranslateXRel",
    "TranslateYRel",
]
RA = "rand-m7-mstd0.5-inc1"


def timm_reference(aug: AugConfig):
    """What `create_transform` builds for `aug`, called directly (no op list possible)."""
    from timm.data import create_transform

    return create_transform(
        input_size=IMAGENET["input_size"],
        is_training=True,
        scale=tuple(aug.scale),
        ratio=tuple(aug.ratio),
        hflip=aug.hflip,
        vflip=aug.vflip,
        color_jitter=None,
        auto_augment=aug.rand_augment,
        re_prob=0.0,
        interpolation=IMAGENET["interpolation"],
        mean=IMAGENET["mean"],
        std=IMAGENET["std"],
    )


def test_without_rand_ops_the_transform_is_unchanged():
    aug = AugConfig(rand_augment=RA, scale=[0.6, 1.0], hflip=0.5, vflip=0.5)
    built = build_train_transform(TrainConfig(aug=aug), IMAGENET)
    assert repr(built) == repr(timm_reference(aug))


def test_the_hand_built_pipeline_matches_timms_for_its_full_op_list():
    # Same steps, order, hparams and fill colour: only the op list may ever differ.
    from timm.data.auto_augment import _RAND_INCREASING_TRANSFORMS

    reference = AugConfig(rand_augment=RA, scale=[0.6, 1.0], hflip=0.5, vflip=0.5)
    full = AugConfig(
        rand_augment=RA,
        scale=[0.6, 1.0],
        hflip=0.5,
        vflip=0.5,
        rand_ops=list(_RAND_INCREASING_TRANSFORMS),
    )
    built = build_train_transform(TrainConfig(aug=full), IMAGENET)
    assert repr(built) == repr(timm_reference(reference))


def test_rand_ops_builds_exactly_those_ops():
    from timm.data.auto_augment import RandAugment

    aug = AugConfig(rand_augment=RA, scale=[0.6, 1.0], hflip=0.5, rand_ops=RECIPE_OPS)
    built = build_train_transform(TrainConfig(aug=aug), IMAGENET)
    (rand_augment,) = [t for t in built.transforms if isinstance(t, RandAugment)]
    names = [op.name for op in rand_augment.ops]
    assert names == RECIPE_OPS
    assert not {"Invert", "SolarizeIncreasing", "SolarizeAdd", "PosterizeIncreasing"} & set(names)
    assert built(crop()).shape == (3, 32, 32)
