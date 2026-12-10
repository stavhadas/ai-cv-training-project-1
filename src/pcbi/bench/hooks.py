"""Stage 5: `pcbi hooks` — what a backbone does to one real crop, module by module.

One val crop goes through a timm backbone at a chosen input size, with `shape_hooks` (yours, in
`pcbi.bench.inspect`) on the modules that matter. The result is a markdown table of each module's
output shape and the stride it implies, saved under ``reports/hooks/``.

**Layouts differ.** ResNet, ConvNeXt and MobileViT produce ``(B, C, H, W)``; timm's Swin keeps its
maps channels-last, ``(B, H, W, C)``; ViT's blocks are token sequences ``(B, N, C)`` with a class
token in front (``N = 1 + H·W``). ViT's ``patch_embed`` is ``(B, H·W, C)`` normally, and
``(B, H, W, C)`` when the model is created with ``dynamic_img_size=True``.

**A new input size.** Above 224 the model is created with ``img_size=<size>``, so timm resamples
the position embeddings once, while loading the weights. With ``--dynamic`` (ViT) it is created
with ``dynamic_img_size=True`` instead, which resamples them on every forward pass. Same shapes,
different inference cost; the report records which one was used.

**Failures are results.** Swin at 256 gives a 64×64 token map, which 7×7 windows do not divide. If
creating the model or the forward pass raises, the exception is saved in place of the table: that
is the observation Step 2 asks for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from pcbi.bench.inspect import remove_hooks, shape_hooks

DEFAULT_IMG_SIZE = 224
DEFAULT_OUT_DIR = Path("reports/hooks")
NUM_CLASSES = 4


@dataclass(frozen=True)
class HooksResult:
    path: Path
    text: str
    ok: bool  # False when model creation or the forward pass raised


def create_model(name: str, img_size: int, dynamic: bool, pretrained: bool = True) -> nn.Module:
    """The model in eval mode; at a size other than 224 it is created at `img_size`."""
    import timm

    kwargs: dict = {}
    if img_size != DEFAULT_IMG_SIZE:
        kwargs["img_size"] = img_size
    if dynamic:
        kwargs["dynamic_img_size"] = True
    return timm.create_model(name, pretrained=pretrained, num_classes=NUM_CLASSES, **kwargs).eval()


def creation_mode(img_size: int, dynamic: bool) -> str:
    if dynamic:
        return "dynamic_img_size=True (position embeddings resampled on every forward pass)"
    if img_size != DEFAULT_IMG_SIZE:
        return f"img_size={img_size} (position embeddings resampled once, at load)"
    return "default size"


def model_kind(model: nn.Module) -> str:
    """``"vit"``, ``"swin"`` or ``"cnn"`` (everything else, read through `feature_info`)."""
    from timm.models.swin_transformer import SwinTransformer
    from timm.models.vision_transformer import VisionTransformer

    if isinstance(model, VisionTransformer):
        return "vit"
    if isinstance(model, SwinTransformer):
        return "swin"
    return "cnn"


def default_modules(model: nn.Module) -> list[str]:
    kind = model_kind(model)
    if kind == "vit":
        last = len(model.blocks) - 1
        return ["patch_embed", "blocks.0", f"blocks.{last // 2}", f"blocks.{last}"]
    if kind == "swin":
        return ["patch_embed", *(f"layers.{i}" for i in range(len(model.layers)))]
    info = getattr(model, "feature_info", None)
    if not info:
        raise ValueError(f"{type(model).__name__} has no feature_info; cannot pick its stages.")
    return [f["module"] for f in info]


def implied_stride(
    shape: tuple[int, ...], img_size: int, kind: str, num_prefix_tokens: int = 0
) -> int | None:
    """``img_size / spatial size``, or None when the shape is not a whole square grid.

    3-D ``(B, N, C)``: the grid side is ``sqrt(N)``, or ``sqrt(N - prefix tokens)`` (ViT's class
    token). 4-D: channels-last for ViT and Swin, channels-first otherwise.
    """
    if len(shape) == 3:
        n = shape[1]
        side = None
        for tokens in (n, n - num_prefix_tokens):
            root = math.isqrt(tokens) if tokens > 0 else 0
            if root and root * root == tokens:
                side = root
                break
    elif len(shape) == 4:
        h, w = (shape[1], shape[2]) if kind in ("vit", "swin") else (shape[2], shape[3])
        side = h if h == w else None
    else:
        side = None
    if not side or img_size % side:
        return None
    return img_size // side


def data_config(model: nn.Module, img_size: int) -> dict:
    """timm's mean/std/interpolation for this model, at the size being tested."""
    from timm.data import resolve_data_config

    cfg = dict(resolve_data_config({}, model=model))
    cfg["input_size"] = (3, img_size, img_size)
    return cfg


def load_val_crop(manifest: Path, crops_dir: Path, data_cfg: dict) -> tuple[torch.Tensor, str]:
    """The first val crop in manifest order, through the eval transform at ``data_cfg``'s size."""
    from pcbi.data.datasets import CropDataset
    from pcbi.data.transforms import build_eval_transform

    transform = build_eval_transform(data_cfg)
    dataset = CropDataset(manifest, crops_dir, split="val", transform=transform)
    sample = dataset[0]
    return sample.image, sample.crop_id


def out_path(out_dir: Path, name: str, img_size: int, dynamic: bool) -> Path:
    stem = f"{name}_{img_size}" + ("_dynamic" if dynamic else "")
    return out_dir / f"{stem.replace('/', '_')}.md"


def format_report(
    name: str,
    img_size: int,
    dynamic: bool,
    crop_id: str | None,
    body: str,
) -> str:
    import timm

    header = [
        f"# {name} at {img_size}",
        "",
        f"- created with: {creation_mode(img_size, dynamic)}",
        f"- crop: {crop_id or '(not loaded)'}",
        f"- timm {timm.__version__}, torch {torch.__version__}",
        "",
    ]
    return "\n".join(header) + body + "\n"


def format_table(records: list[tuple[str, tuple[int, ...]]], img_size: int, kind: str,
                 num_prefix_tokens: int) -> str:
    lines = ["| module | output shape | implied stride |", "| --- | --- | --- |"]
    for module, shape in records:
        stride = implied_stride(shape, img_size, kind, num_prefix_tokens)
        lines.append(f"| {module} | {tuple(shape)} | {stride if stride is not None else '—'} |")
    return "\n".join(lines)


def run_hooks(
    name: str,
    img_size: int,
    dynamic: bool,
    manifest: Path,
    crops_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    pretrained: bool = True,
) -> HooksResult:
    """Run one val crop through `name` at `img_size` with shape hooks; write and return the report.

    Raises:
        ValueError: `name` is not a timm model, or a default module name is not in the model.
    """
    import timm

    if not timm.is_model(name):
        raise ValueError(f"{name!r} is not a timm model name (see timm.list_models).")

    path = out_path(out_dir, name, img_size, dynamic)
    crop_id = None
    try:
        model = create_model(name, img_size, dynamic, pretrained)
    except Exception as exc:  # noqa: BLE001 - a refused size is the observation, not a crash
        body = f"Creating the model raised **{type(exc).__name__}**: {exc}"
        ok = False
    else:
        kind = model_kind(model)
        image, crop_id = load_val_crop(manifest, crops_dir, data_config(model, img_size))
        records, handles = shape_hooks(model, default_modules(model))
        try:
            with torch.no_grad():
                model(image[None])
        except Exception as exc:  # noqa: BLE001 - see above
            body = f"The forward pass raised **{type(exc).__name__}**: {exc}"
            ok = False
        else:
            prefix = getattr(model, "num_prefix_tokens", 0)
            body = format_table(records, img_size, kind, prefix)
            ok = True
        finally:
            remove_hooks(handles)

    text = format_report(name, img_size, dynamic, crop_id, body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return HooksResult(path, text, ok)
