"""`pcbi hooks`: the shape table on a real (fixture) crop, strides, and a refused input."""

import csv

import pytest
import torch
from PIL import Image
from torch import nn
from typer.testing import CliRunner

from pcbi.bench import hooks as hooks_mod
from pcbi.bench.hooks import implied_stride, out_path
from pcbi.cli import app

runner = CliRunner()


@pytest.fixture
def crops(tmp_path):
    """One val crop (and one train crop, so the split filter has something to skip)."""
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    rows = []
    for crop_id, split in (("train_a", "train"), ("val_a", "val")):
        Image.new("RGB", (40, 40), (120, 80, 40)).save(crops_dir / f"{crop_id}.png")
        rows.append({"crop_id": crop_id, "label": "normal", "split": split})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["crop_id", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest, crops_dir


def table(text):
    """{module: (shape, stride)} from the report's markdown table."""
    out = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 3 and cells[0] not in ("module", "---"):
            out[cells[0]] = (cells[1], cells[2])
    return out


def test_hooks_smoke_vit_s_at_224(crops, tmp_path):
    manifest, crops_dir = crops
    out = tmp_path / "hooks"
    result = runner.invoke(
        app,
        ["hooks", "--model", "vit_small_patch16_224", "--no-pretrained",
         "--manifest", str(manifest), "--crops-dir", str(crops_dir), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    saved = out_path(out, "vit_small_patch16_224", 224, False)
    assert saved.is_file()
    rows = table(saved.read_text(encoding="utf-8"))
    assert rows == {
        "patch_embed": ("(1, 196, 384)", "16"),
        "blocks.0": ("(1, 197, 384)", "16"),
        "blocks.5": ("(1, 197, 384)", "16"),
        "blocks.11": ("(1, 197, 384)", "16"),
    }
    assert "crop: val_a" in saved.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("shape", "img_size", "kind", "prefix", "expected"),
    [
        ((1, 256, 56, 56), 224, "cnn", 0, 4),  # NCHW
        ((1, 7, 7, 768), 224, "swin", 0, 32),  # NHWC
        ((1, 196, 384), 224, "vit", 1, 16),  # patch tokens, no class token yet
        ((1, 257, 384), 256, "vit", 1, 16),  # 16x16 + class token at 256
        ((1, 16, 16, 384), 256, "vit", 1, 16),  # dynamic_img_size patch_embed is NHWC
        ((1, 200, 384), 224, "vit", 1, None),  # not a square grid
        ((1, 384), 224, "vit", 1, None),  # pooled: no grid
    ],
)
def test_implied_stride(shape, img_size, kind, prefix, expected):
    assert implied_stride(shape, img_size, kind, prefix) == expected


class Refuses(nn.Module):
    """A model whose forward raises, the way Swin may at a window-incompatible size."""

    feature_info = [{"module": "conv"}]

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)

    def forward(self, x):
        raise RuntimeError("input size not divisible by window size")


def test_a_refused_forward_is_saved_and_exits_zero(crops, tmp_path, monkeypatch):
    manifest, crops_dir = crops
    monkeypatch.setattr(hooks_mod, "create_model", lambda *a, **k: Refuses())
    out = tmp_path / "hooks"
    result = runner.invoke(
        app,
        ["hooks", "--model", "resnet50", "--no-pretrained", "--img-size", "256",
         "--manifest", str(manifest), "--crops-dir", str(crops_dir), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    text = out_path(out, "resnet50", 256, False).read_text(encoding="utf-8")
    assert "RuntimeError" in text and "window size" in text
    assert "| module |" not in text


def test_unknown_model_name_exits_one(crops, tmp_path):
    manifest, crops_dir = crops
    result = runner.invoke(
        app,
        ["hooks", "--model", "not_a_model", "--manifest", str(manifest),
         "--crops-dir", str(crops_dir), "--out", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "not a timm model" in result.output


def test_hooks_are_removed_after_the_run(crops, tmp_path, monkeypatch):
    manifest, crops_dir = crops
    model = hooks_mod.create_model("vit_small_patch16_224", 224, False, pretrained=False)
    monkeypatch.setattr(hooks_mod, "create_model", lambda *a, **k: model)
    hooks_mod.run_hooks("vit_small_patch16_224", 224, False, manifest, crops_dir, tmp_path,
                        pretrained=False)
    assert not model.blocks[0]._forward_hooks
    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224))  # no leftover hook to fire
