"""Stage 4: `pcbi aug-gallery` — look at what the augmentation actually does to the crops.

Two images, both drawn from the *train* split through the config's own train pipeline
(`pcbi.data.augment.build_train_transform`) and mixer (`build_mixup_and_loss`), so what you see is
exactly what the model trains on:

- ``<stem>_aug.png``: four crops, one per class, each drawn ``n // 4`` times. The point is to check
  that a random-resized crop never cuts the joint away and that RandAugment's colour operations do
  not turn one class into another.
- ``<stem>_mix.png`` (only when Mixup or CutMix is on): eight mixed pairs, each row input A, input B
  and the mixed image, captioned with its soft label to two decimals. The mixer is called once per
  pair, so each row has its own lambda and its own Mixup-or-CutMix draw; one batch of 16 would
  share a single lambda.

Tensors are denormalised with the backbone's own mean and std (``data_cfg``) for display.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pcbi.data.augment import build_mixup_and_loss, build_train_transform
from pcbi.data.datasets import CLASS_ORDER, CropDataset
from pcbi.train.config import TrainConfig

DEFAULT_OUT_DIR = Path("reports/aug")
MIX_PAIRS = 8
SHORT = {"excess": "exc", "spike": "spk", "normal": "nor", "insufficient": "ins"}


def to_image(tensor: torch.Tensor, data_cfg: dict[str, Any]) -> np.ndarray:
    """A normalised ``(3, H, W)`` tensor back to an ``(H, W, 3)`` array in [0, 1] for display."""
    mean = torch.tensor(data_cfg["mean"]).view(3, 1, 1)
    std = torch.tensor(data_cfg["std"]).view(3, 1, 1)
    return (tensor.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def soft_label_caption(row: torch.Tensor) -> str:
    """``exc 0.62 · spk 0.36 · nor 0.01 · ins 0.01``, in `CLASS_ORDER`."""
    return " · ".join(
        f"{SHORT.get(name, name)} {value:.2f}"
        for name, value in zip(CLASS_ORDER, row.tolist(), strict=True)
    )


def pick_one_per_class(dataset: CropDataset, rng: random.Random) -> list[int]:
    """One seeded index per class in `CLASS_ORDER` (classes absent from the split are skipped)."""
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(dataset.labels):
        by_class.setdefault(int(label), []).append(idx)
    return [rng.choice(by_class[c]) for c in range(len(CLASS_ORDER)) if c in by_class]


def pick_pairs(dataset: CropDataset, rng: random.Random, n_pairs: int) -> list[tuple[int, int]]:
    """Seeded pairs of distinct crops, preferring two different classes so the mix is visible."""
    pairs = []
    for _ in range(n_pairs):
        a = rng.randrange(len(dataset))
        others = [i for i in range(len(dataset)) if dataset.labels[i] != dataset.labels[a]]
        others = others or [i for i in range(len(dataset)) if i != a] or [a]
        pairs.append((a, rng.choice(others)))
    return pairs


def make_aug_gallery(
    cfg: TrainConfig,
    data_cfg: dict[str, Any],
    manifest: Path,
    crops_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    n: int = 16,
    seed: int = 0,
    stem: str = "aug",
) -> list[Path]:
    """Write the augmentation grid, and the mix grid if mixing is on. Returns the paths written."""
    if cfg.aug is None:
        raise ValueError("the config has no aug: section; there is no augmentation to show.")
    if n < 4 or n % 4:
        raise ValueError(f"--n must be a positive multiple of 4 (4 crops x n/4 draws), got {n}.")

    import matplotlib

    matplotlib.use("Agg")  # no display on Kaggle or CI; must precede pyplot's import
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    np.random.seed(seed)  # timm's Mixup draws lambda with numpy
    torch.manual_seed(seed)
    random.seed(seed)  # timm's PIL transforms draw with the global `random`

    dataset = CropDataset(manifest, crops_dir, "train", transform=None)
    transform = build_train_transform(cfg, data_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # Grid 1: the same crops, several draws each.
    picks = pick_one_per_class(dataset, rng)
    draws = n // 4
    fig, axes = plt.subplots(
        len(picks), draws, figsize=(2.2 * draws, 2.4 * len(picks)), squeeze=False
    )
    for row, idx in enumerate(picks):
        sample = dataset[idx]
        for col in range(draws):
            ax = axes[row][col]
            ax.imshow(to_image(transform(sample.image), data_cfg))
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{CLASS_ORDER[sample.label]}\n{sample.crop_id}", fontsize=7)
    fig.suptitle(f"{stem}: {draws} augmented draws per crop", fontsize=10)
    fig.tight_layout()
    path = out_dir / f"{stem}_aug.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    written.append(path)

    # Grid 2: mixed pairs with their soft labels.
    if not cfg.aug.mixes:
        print("mixup_alpha and cutmix_alpha are both 0: no mix grid.")
        return written
    mixup_fn, _ = build_mixup_and_loss(cfg)
    fig, axes = plt.subplots(MIX_PAIRS, 3, figsize=(7.5, 2.4 * MIX_PAIRS), squeeze=False)
    for row, (a, b) in enumerate(pick_pairs(dataset, rng, MIX_PAIRS)):
        first, second = dataset[a], dataset[b]
        images = torch.stack([transform(first.image), transform(second.image)])
        labels = torch.tensor([first.label, second.label])
        mixed, soft = mixup_fn(images.clone(), labels)
        panels = (
            (images[0], f"A: {CLASS_ORDER[first.label]}"),
            (images[1], f"B: {CLASS_ORDER[second.label]}"),
            (mixed[0], soft_label_caption(soft[0])),
        )
        for col, (tensor, title) in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(to_image(tensor, data_cfg))
            ax.set_title(title, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{stem}: {MIX_PAIRS} mixed pairs (A, B, mixed + soft label)", fontsize=10)
    fig.tight_layout()
    path = out_dir / f"{stem}_mix.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    written.append(path)
    return written
