"""Tests for `src/pcbi/train/ema.py`: CPU, a two-layer model, synthetic batches."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pcbi.train.config import TrainConfig, TrainLoopConfig
from pcbi.train.ema import EmaUpdater, build_ema
from pcbi.train.loop import train_one_epoch


def make_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))


def make_loader(n_batches: int, batch_size: int = 2) -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    n = n_batches * batch_size
    images = torch.randn(n, 3, 2, 2, generator=generator)
    labels = torch.arange(n) % 4
    crop_ids = [f"c{i}" for i in range(n)]

    class WithIds(TensorDataset):
        def __getitem__(self, idx):
            image, label = super().__getitem__(idx)
            return image, label, crop_ids[idx]

    return DataLoader(WithIds(images, labels), batch_size=batch_size)


def config(decay) -> TrainConfig:
    return TrainConfig(train=TrainLoopConfig(ema_decay=decay))


def recording(ema) -> list[int]:
    """Wrap `ema.update` so each call's `step` is recorded (and the update still happens)."""
    steps: list[int] = []
    update = ema.update

    def spy(model, step=None):
        steps.append(step)
        update(model, step=step)

    ema.update = spy
    return steps


def test_ema_off_builds_nothing():
    assert build_ema(make_model(), config(None)) is None


def test_ema_updates_once_per_optimizer_step_with_accumulation():
    model = make_model()
    initial = [p.detach().clone() for p in model.parameters()]
    ema = build_ema(model, config(0.9))
    steps = recording(ema)
    updater = EmaUpdater(ema, model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    for epoch_steps in ([1, 2], [1, 2, 3, 4]):
        result = train_one_epoch(
            model,
            make_loader(n_batches=8),  # 8 micro-batches at accum 4 = 2 optimizer steps
            optimizer,
            nn.CrossEntropyLoss(),
            "cpu",
            accum_steps=4,
            on_optimizer_step=updater,
        )
        updater.end_epoch(result.optimizer_steps)
        assert result.optimizer_steps == 2
        assert steps == epoch_steps  # global and 1-based: the second epoch continues at 3

    ema_params = list(ema.module.parameters())
    assert any(not torch.equal(e, i) for e, i in zip(ema_params, initial, strict=True))
    assert any(not torch.equal(e, m) for e, m in zip(ema_params, model.parameters(), strict=True))


def test_the_first_update_copies_the_weights():
    model = make_model()
    ema = build_ema(model, config(0.98))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    EmaUpdater(ema, model)(0)  # global step 1: timm uses decay 0, a plain copy
    for e, m in zip(ema.module.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(e, m)
