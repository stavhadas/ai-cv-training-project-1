"""Stage 2: the preprocessing a crop goes through on its way into a backbone.

Every timm backbone was pretrained with its own resize, normalization and interpolation, and
`timm.data.resolve_data_config(model=...)` hands those back as a dict. Using one model's constants
on another silently mis-normalises the input: the model still trains, the loss still falls, and the
benchmark quietly compares a correctly-fed network against a badly-fed one. So nothing here is
hard-coded — every value comes from the `data_config` the caller passes in.

The crops arrive square, because `pcbi make-crops` squares the box at extraction (see
`crops.crop_box`). That removes the decision this module would otherwise have to make: resizing a
square crop to a square input is a pure scale, with no aspect distortion, no centre-crop discarding
the edges of the joint, and no letterbox bars. Anything here that starts reasoning about aspect
ratio is solving a problem that was already solved upstream.

Two pipelines, deliberately separate:

- **eval** is what val and test are measured through. It must be deterministic — the same crop must
  produce the same tensor on every call, in every process, forever — or a number cannot be compared
  against the one recorded last week.
- **train** without augmentation is the eval pipeline, so a run with no ``aug:`` section differs
  from eval only in shuffling. Augmentation (Stage 4) lives in `pcbi.data.augment`, on the train
  side only, never in the eval pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torchvision.transforms import v2
import torch

# timm names its interpolation modes as strings; torchvision wants an enum member.
INTERPOLATION = {
    "nearest": v2.InterpolationMode.NEAREST,
    "bilinear": v2.InterpolationMode.BILINEAR,
    "bicubic": v2.InterpolationMode.BICUBIC,
    "lanczos": v2.InterpolationMode.LANCZOS,
}
DEFAULT_INTERPOLATION = "bicubic"


def input_size(data_config: dict[str, Any]) -> tuple[int, int]:
    """The (height, width) a backbone expects, from timm's `input_size` triple `(C, H, W)`."""
    _, height, width = data_config["input_size"]
    return (height, width)


def interpolation_mode(data_config: dict[str, Any]) -> v2.InterpolationMode:
    """The resampling filter this backbone was pretrained with."""
    name = data_config.get("interpolation") or DEFAULT_INTERPOLATION
    if name not in INTERPOLATION:
        raise ValueError(
            f"unknown interpolation {name!r}; expected one of {', '.join(sorted(INTERPOLATION))}."
        )
    return INTERPOLATION[name]


def build_eval_transform(data_config: dict[str, Any]) -> Callable:
    """Build the deterministic preprocessing pipeline used for val, test and inference.

    Args:
        data_config: timm's resolved data config for the backbone being fed.

    Returns:
        **One callable**, not a list — ``PIL.Image.Image`` in, ``torch.Tensor`` out, of dtype
        ``torch.float32`` and shape ``(3, H, W)`` with ``(H, W) == input_size(data_config)``.
        ``v2`` provides a container transform that chains a list of transforms into a single
        callable; that container is what this returns.

    What it has to do, in three stages and in this order:

    1. **Resize** to ``input_size(data_config)`` — the helper above returns the ``(H, W)`` you
       need. Pass the resampling filter from ``interpolation_mode(data_config)``, also above;
       leaving it at the library default means every backbone gets resampled the same way
       regardless of how it was pretrained. The crops are already square, so this is a pure scale:
       no aspect-ratio decision, no centre crop, nothing to choose.

    2. **Convert to a float32 tensor scaled to [0, 1].** In ``v2`` this is *two* transforms, not
       one, and this is the step most likely to go wrong. The first wraps the PIL image as an image
       tensor, still 8-bit integers in 0-255. The second casts it to ``torch.float32`` — and that
       cast takes a flag controlling whether values are **rescaled** from 0-255 into 0-1. Left off,
       you get float32 values like ``237.0``, the normalization below then subtracts a mean of
       ``0.485`` from them, and the model receives inputs two orders of magnitude off. It trains.
       The loss falls. The number is quietly wrong. Turn the rescaling on.

       (The older ``transforms.ToTensor`` did the wrap and the scale together, which is why most
       examples you will find show one call where ``v2`` wants two.)

    3. **Normalize** with ``data_config["mean"]`` and ``data_config["std"]`` — per-channel
       sequences of three. This must come *after* stage 2: normalizing 0-255 integers is either an
       error or silently meaningless depending on dtype.

    Two hard requirements, both about the numbers this pipeline is measured through:

    **Deterministic.** Same crop, same tensor — every call, every worker process, every machine,
    indefinitely. No random resize, no random crop, no flip, no jitter. Every transform you reach
    for here should be one whose output depends only on its input. If this pipeline ever becomes
    stochastic, a val score stops being comparable with the one recorded yesterday, and comparing
    scores across runs is the entire point of the frozen split.

    **No hard-coded constants.** Every value comes from ``data_config``, which
    ``timm.data.resolve_data_config(model=...)`` fills in per backbone. Writing the ImageNet mean
    and std as literals works for most models and silently mis-normalises the rest — a bug that
    degrades a model without ever raising, so nothing surfaces it except a benchmark result you
    cannot explain. ``test_normalization_comes_from_the_config_not_from_a_literal`` is the guard:
    it pushes one crop through a ``mean=0, std=1`` config and through an ImageNet one and asserts
    the two tensors differ. Hard-code the constants and both paths produce the same tensor.

    Worth knowing: the returned tensor is **not** confined to ``[0, 1]``. Stage 2 lands it there,
    then stage 3 shifts and scales it away again — with ImageNet constants the range is roughly
    ``[-2.1, 2.6]``. Only a ``mean=0, std=1`` config leaves it in ``[0, 1]``, which is exactly why
    the test uses those values.
    """
    # === YOUR CODE: compose the deterministic resize -> float32 tensor -> normalize pipeline ===
    # Resize
    input_size_tuple = input_size(data_config)
    interpolation = interpolation_mode(data_config)
    resize_transform = v2.Resize(size=input_size_tuple, interpolation=interpolation)

    transform = v2.Compose([
        resize_transform,
        v2.ToImage(),  # Convert to tensor (0-255)
        v2.ConvertImageDtype(torch.float32),  # Convert to float32
        v2.Normalize(mean=data_config["mean"], std=data_config["std"])  # Normalize
    ])
    return transform
    # === END YOUR CODE ===


def build_train_transform(data_config: dict[str, Any]) -> Callable:
    """The training pipeline *without* augmentation: exactly the eval pipeline.

    Used for every config with no ``aug:`` section (see `pcbi.data.augment.build_train_transform`,
    which is what `pcbi train` calls). Returning eval verbatim is deliberate: such a run differs
    from evaluation only in shuffling, so if train and val diverge, the cause is the model or the
    split and not a preprocessing difference nobody chose.

    Augmentation (random-resized crop, flips, RandAugment, Mixup/CutMix) lives in
    `pcbi.data.augment`, never here and never in `build_eval_transform`: an augmentation reaching
    the eval pipeline would make val and test stochastic, and a stochastic val score cannot be
    compared against one recorded last week.

    Args:
        data_config: timm's resolved data config, passed through to `build_eval_transform`.

    Returns:
        The `build_eval_transform` callable: PIL in, normalized float32 ``(3, H, W)`` tensor out.
    """
    return build_eval_transform(data_config)
