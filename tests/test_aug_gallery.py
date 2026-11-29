"""Tests for `src/pcbi/data/aug_gallery.py`: tiny PNG crops, a 32-px data config, no model."""

import csv

import pytest
import torch
from PIL import Image

from pcbi.data.aug_gallery import make_aug_gallery, soft_label_caption
from pcbi.data.datasets import CLASS_ORDER
from pcbi.train.config import AugConfig, TrainConfig

DATA_CFG = {
    "input_size": (3, 32, 32),
    "mean": (0.485, 0.456, 0.406),
    "std": (0.229, 0.224, 0.225),
    "interpolation": "bicubic",
}


@pytest.fixture
def crops(tmp_path):
    """Three train crops per class, each a different flat colour."""
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    rows = []
    for label_index, label in enumerate(CLASS_ORDER):
        for k in range(3):
            crop_id = f"train_{label}_{k}"
            value = 30 + label_index * 60 + k * 5
            Image.new("RGB", (40, 40), (value, 255 - value, value)).save(
                crops_dir / f"{crop_id}.png"
            )
            rows.append({"crop_id": crop_id, "label": label, "split": "train"})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["crop_id", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest, crops_dir


def config(**aug) -> TrainConfig:
    return TrainConfig(aug=AugConfig(scale=[0.6, 1.0], hflip=0.5, **aug))


def test_with_mixup_both_grids_are_written(crops, tmp_path):
    paths = make_aug_gallery(config(mixup_alpha=0.2), DATA_CFG, *crops, tmp_path / "out", n=8)
    assert [p.name for p in paths] == ["aug_aug.png", "aug_mix.png"]
    for path in paths:
        with Image.open(path) as image:
            assert image.width > 100 and image.height > 100


def test_without_mixing_only_the_augmentation_grid_is_written(crops, tmp_path):
    paths = make_aug_gallery(config(), DATA_CFG, *crops, tmp_path / "out", stem="cfg")
    assert [p.name for p in paths] == ["cfg_aug.png"]


def test_n_must_be_a_multiple_of_four(crops, tmp_path):
    with pytest.raises(ValueError, match="multiple of 4"):
        make_aug_gallery(config(), DATA_CFG, *crops, tmp_path / "out", n=10)


def test_a_config_without_aug_is_refused(crops, tmp_path):
    with pytest.raises(ValueError, match="aug"):
        make_aug_gallery(TrainConfig(), DATA_CFG, *crops, tmp_path / "out")


def test_the_caption_is_the_soft_label_to_two_decimals_in_class_order():
    row = torch.zeros(len(CLASS_ORDER))
    row[0], row[-1] = 0.625, 0.375
    caption = soft_label_caption(row)
    assert caption.split(" · ")[0].endswith("0.62") or caption.split(" · ")[0].endswith("0.63")
    assert caption.count(" · ") == len(CLASS_ORDER) - 1
    assert caption.split(" · ")[-1].endswith("0.38") or caption.split(" · ")[-1].endswith("0.37")
