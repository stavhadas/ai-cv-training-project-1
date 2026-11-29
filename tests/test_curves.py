"""`pcbi compare-curves`' plotting, on hand-built curves (no W&B needed)."""

import pytest
from PIL import Image

from pcbi.eval.curves import Curve, default_out, plot_curves

KEYS = ["val/loss", "val_ema/loss", "train/loss"]


def test_plot_writes_a_png_even_when_a_run_lacks_a_key(tmp_path):
    epochs = [1.0, 2.0, 3.0]
    full = Curve(
        "a1",
        "a1 · s4_recipe · full",
        {"val/loss": (epochs, [1.0, 0.8, 0.7]), "val_ema/loss": (epochs, [1.1, 0.9, 0.7]),
         "train/loss": (epochs, [1.2, 1.0, 0.9])},
    )
    no_ema = Curve(
        "b2",
        "b2 · s4_recipe · no EMA",
        {"val/loss": (epochs, [1.0, 0.9, 0.8]), "train/loss": (epochs, [1.2, 1.1, 1.0])},
        missing=("val_ema/loss",),
    )
    out = plot_curves([full, no_ema], KEYS, tmp_path / "sub" / "c.png")
    assert out.is_file()
    with Image.open(out) as image:
        assert image.width > image.height  # three panels side by side


def test_plot_refuses_when_no_run_has_any_key(tmp_path):
    empty = Curve("a1", "a1", {}, missing=tuple(KEYS))
    with pytest.raises(ValueError, match="None of the runs"):
        plot_curves([empty, empty], KEYS, tmp_path / "c.png")


def test_default_out_names_the_runs():
    assert default_out(["a1", "b2"]).as_posix() == "reports/curves/a1_b2.png"
