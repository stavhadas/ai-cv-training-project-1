"""Tests for `src/pcbi/train/optim.py`, plus the gradient-accumulation equivalence it relies on.

CPU only, no network: timm models are built with ``pretrained=False`` and run on 32x32 inputs.
"""

import timm
import torch
from torch import nn

from pcbi.train.config import OptimConfig, TrainConfig
from pcbi.train.optim import (
    build_optimizer,
    build_scheduler,
    lr_trace,
    schedule_steps,
    steps_per_epoch,
    warmup_cosine,
)

WARMUP, TOTAL, MIN_RATIO = 21, 280, 0.01


def recipe(**optim) -> TrainConfig:
    values = {"lr": 5e-4, "weight_decay": 0.05, "warmup_epochs": 3, "epochs": 40}
    values.update(optim)
    values.setdefault("min_lr_ratio", MIN_RATIO)
    return TrainConfig(optim=OptimConfig(**values))


# --- warmup_cosine --------------------------------------------------------------------------------


def test_warmup_cosine_hits_its_landmarks():
    assert abs(warmup_cosine(20, WARMUP, TOTAL, MIN_RATIO) - 1.0) < 1e-9  # end of warmup
    assert abs(warmup_cosine(150, WARMUP, TOTAL, MIN_RATIO) - (0.5 + MIN_RATIO / 2)) < 1e-3
    assert abs(warmup_cosine(279, WARMUP, TOTAL, MIN_RATIO) - MIN_RATIO) < 1e-6  # last step


def test_warmup_cosine_rises_during_warmup_and_falls_after():
    values = [warmup_cosine(s, WARMUP, TOTAL, MIN_RATIO) for s in range(TOTAL)]
    warmup, decay = values[:WARMUP], values[WARMUP - 1 :]
    assert all(a < b for a, b in zip(warmup, warmup[1:], strict=False))
    assert all(a > b for a, b in zip(decay, decay[1:], strict=False))


def test_no_warmup_and_min_ratio_one_is_a_constant_lr():
    assert {warmup_cosine(s, 0, 100, 1.0) for s in range(100)} == {1.0}


# --- steps and the scheduler ---------------------------------------------------------------------


def test_build_scheduler_counts_optimizer_steps():
    cfg = recipe()
    assert schedule_steps(cfg, steps_per_epoch=7) == (21, 280)

    model = nn.Linear(4, 4)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=7)
    lrs = []
    for _ in range(280):
        lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
    assert abs(lrs[0] - 5e-4 / 21) < 1e-12  # first warmup step
    assert abs(lrs[20] - 5e-4) < 1e-12  # peak at the 21st step
    assert lrs[21] < lrs[20]
    assert abs(lrs[279] - 5e-4 * MIN_RATIO) < 1e-12


def test_accumulation_leaves_the_step_counts_unchanged():
    # 238 train crops: 7 full batches of 32, or 29 full micro-batches of 8 = 7 full groups of 4.
    plain = steps_per_epoch(238, micro_batch=32, accum_steps=1, drop_last=True)
    accumulated = steps_per_epoch(238, micro_batch=8, accum_steps=4, drop_last=True)
    assert plain == accumulated == 7
    assert schedule_steps(recipe(), plain) == schedule_steps(recipe(), accumulated) == (21, 280)


def test_steps_per_epoch_keeps_partial_groups_without_drop_last():
    assert steps_per_epoch(238, micro_batch=32, accum_steps=1, drop_last=False) == 8
    assert steps_per_epoch(238, micro_batch=8, accum_steps=4, drop_last=False) == 8  # 30 / 4


# --- the optimizer -------------------------------------------------------------------------------


def test_without_optim_the_stage_2_optimizer_runs_at_a_constant_lr():
    cfg = TrainConfig(optimizer="sgd", lr=0.01)
    model = nn.Linear(4, 4)
    optimizer = build_optimizer(model, cfg)
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["momentum"] == 0.9
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=7)
    for _ in range(50):
        assert optimizer.param_groups[0]["lr"] == 0.01
        scheduler.step()


def test_layer_decay_raises_the_lr_from_stem_to_head():
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=4, img_size=32)
    optimizer = build_optimizer(model, recipe(lr=1e-3, layer_decay=0.75))
    assert isinstance(optimizer, torch.optim.AdamW)

    # Groups come in parameter order, stem first. A layer has a decay and a no-decay group sharing
    # one LR, so the per-layer LRs are the distinct values.
    lrs = [group["lr"] for group in optimizer.param_groups]
    per_layer = list(dict.fromkeys(lrs))
    assert len(per_layer) > 2
    assert all(a < b for a, b in zip(per_layer, per_layer[1:], strict=False))
    assert lrs == sorted(lrs)
    assert abs(lrs[-1] - 1e-3) < 1e-12  # the head trains at the full LR
    assert abs(per_layer[1] / per_layer[0] - 1 / 0.75) < 1e-9

    # Norms and biases (1-D) get no weight decay.
    for group in optimizer.param_groups:
        if any(p.ndim <= 1 for p in group["params"]):
            assert group["weight_decay"] == 0.0


def test_lr_trace_keeps_the_llrd_ratio_throughout_the_schedule():
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=4, img_size=32)
    trace, scales = lr_trace(model, recipe(layer_decay=0.75), steps_per_epoch=7)
    assert len(trace["first"]) == 280
    assert scales["last"] == 1.0 and scales["first"] < scales["mid"] < scales["last"]
    for step in (0, 20, 150, 279):
        ratio = trace["first"][step] / trace["last"][step]
        assert abs(ratio - scales["first"]) < 1e-9


# --- gradient accumulation equivalence ------------------------------------------------------------


def grads_full_vs_accumulated(model: nn.Module, batch: int = 32, accum: int = 4):
    """Gradients from one backward over `batch` samples vs. `accum` backwards over slices of it."""
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(batch, 3, 32, 32, generator=generator)
    labels = torch.randint(0, 4, (batch,), generator=generator)
    criterion = nn.CrossEntropyLoss()
    model.train()

    model.zero_grad(set_to_none=True)
    criterion(model(images), labels).backward()
    full = [p.grad.clone() for p in model.parameters()]

    model.zero_grad(set_to_none=True)
    for chunk_images, chunk_labels in zip(images.chunk(accum), labels.chunk(accum), strict=True):
        (criterion(model(chunk_images), chunk_labels) / accum).backward()
    accumulated = [p.grad.clone() for p in model.parameters()]
    return full, accumulated


def test_accumulation_equivalence():
    # ViT has LayerNorm, not BatchNorm: every sample is normalised on its own, so the mean loss of
    # 32 samples is exactly the average of four 8-sample mean losses, and so are the gradients.
    torch.manual_seed(0)
    vit = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=4, img_size=32)
    full, accumulated = grads_full_vs_accumulated(vit)
    for a, b in zip(full, accumulated, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    # ResNet50 in train() mode normalises with BatchNorm, whose mean and variance are computed over
    # the current batch. Four micro-batches of 8 are normalised by four different sets of
    # statistics, not the one set of the full 32, so the network computes a different function
    # and the gradients differ. Accumulation is only exact without batch-dependent layers.
    torch.manual_seed(0)
    resnet = timm.create_model("resnet50", pretrained=False, num_classes=4)
    full, accumulated = grads_full_vs_accumulated(resnet)
    assert not all(
        torch.allclose(a, b, atol=1e-5, rtol=1e-4) for a, b in zip(full, accumulated, strict=True)
    )
