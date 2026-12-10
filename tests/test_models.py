"""Tests for `pcbi.train.models` and `pcbi.train.config`.

`build_model` is tested with ``pretrained=False`` so nothing needs the network; the one place that
matters for pretrained weights (the exact tag) is a config concern and is covered by the shipped
YAML loading cleanly.
"""

from pathlib import Path

import pytest
import torch
from omegaconf.errors import ConfigKeyError, ValidationError

from pcbi.train.config import TrainConfig, load_config
from pcbi.train.models import build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "configs" / "exp" / "s2_first.yaml"


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# --- build_model ----------------------------------------------------------------------------------


def test_build_model_outputs_one_logit_per_class():
    model, _ = build_model("resnet18", 4, pretrained=False)
    model.eval()
    with torch.inference_mode():
        out = model(torch.zeros(3, 3, 64, 64))
    assert out.shape == (3, 4)


def test_build_model_returns_a_data_config_with_what_the_transform_needs():
    _, data_config = build_model("resnet18", 4, pretrained=False)
    for key in ("input_size", "mean", "std", "interpolation"):
        assert key in data_config


def test_build_model_prints_total_and_trainable_parameter_counts(capsys):
    model, _ = build_model("resnet18", 4, pretrained=False)
    total, trainable = count_parameters(model)
    printed = capsys.readouterr().out
    assert f"{total:,}" in printed
    assert f"{trainable:,}" in printed
    assert total == trainable  # nothing is frozen by the factory


def test_a_different_head_size_changes_the_output_width():
    model, _ = build_model("resnet18", 7, pretrained=False)
    model.eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 7)


# --- config loader --------------------------------------------------------------------------------


def test_the_shipped_config_loads():
    cfg = load_config(SHIPPED_CONFIG)
    assert isinstance(cfg, TrainConfig)
    assert cfg.model == "resnet50.a1_in1k"
    assert cfg.optimizer in ("sgd", "adam")


def test_omitted_keys_fall_back_to_defaults(tmp_path):
    cfg = load_config(write_yaml(tmp_path, "lr: 0.5\n"))
    assert cfg.lr == 0.5
    assert cfg.imbalance.mode == "none"


def test_an_unknown_top_level_key_fails_loudly(tmp_path):
    with pytest.raises(ConfigKeyError, match="learning_rate"):
        load_config(write_yaml(tmp_path, "learning_rate: 0.1\n"))


def test_an_unknown_imbalance_key_fails_loudly(tmp_path):
    with pytest.raises(ConfigKeyError, match="modee"):
        load_config(write_yaml(tmp_path, "imbalance:\n  modee: none\n"))


def test_a_misspelled_section_name_fails_loudly(tmp_path):
    with pytest.raises(ConfigKeyError, match="imbalence"):
        load_config(write_yaml(tmp_path, "imbalence:\n  mode: none\n"))


def test_a_wrongly_typed_value_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, "epochs: many\n"))


@pytest.mark.parametrize(
    "text, match",
    [
        ("optimizer: rmsprop\n", "optimizer"),
        ("lr: 0\n", "lr"),
        ("epochs: 0\n", "epochs"),
        ("batch_size: 0\n", "batch_size"),
        ("imbalance:\n  mode: oversample\n", "imbalance.mode"),
        ("imbalance:\n  weight_scheme: sqrt\n", "weight_scheme"),
        ("imbalance:\n  beta: 1.0\n", "beta"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_yaml(tmp_path, text))


# --- Stage 4: the optim: and train: sections -----------------------------------------------------

RECIPE_CONFIG = REPO_ROOT / "configs" / "recipe_v1.yaml"


def test_a_config_without_optim_keeps_the_stage_2_defaults():
    cfg = load_config(SHIPPED_CONFIG)
    assert cfg.optim is None
    assert (cfg.train.amp, cfg.train.accum_steps) == (False, 1)


def test_the_recipe_config_loads_and_its_epochs_drive_the_run():
    cfg = load_config(RECIPE_CONFIG)
    assert cfg.optim is not None
    assert (cfg.optim.lr, cfg.optim.layer_decay, cfg.optim.warmup_epochs) == (5e-4, None, 3)
    assert cfg.epochs == cfg.optim.epochs == 40
    assert cfg.train.amp is True


@pytest.mark.parametrize("key", ["lr: 0.01", "epochs: 5", "optimizer: adam"])
def test_optim_together_with_a_top_level_optimizer_key_is_rejected(tmp_path, key):
    with pytest.raises(ValueError, match="optim"):
        load_config(write_yaml(tmp_path, f"{key}\noptim:\n  lr: 0.001\n"))


def test_a_top_level_override_on_an_optim_config_is_rejected():
    with pytest.raises(ValueError, match="optim"):
        load_config(RECIPE_CONFIG, ["lr=0.1"])


def test_an_unknown_optim_key_fails_loudly(tmp_path):
    with pytest.raises(ConfigKeyError):
        load_config(write_yaml(tmp_path, "optim:\n  learning_rate: 0.001\n"))


@pytest.mark.parametrize(
    "text, match",
    [
        ("optim:\n  layer_decay: 1.5\n", "layer_decay"),
        ("optim:\n  epochs: 3\n  warmup_epochs: 3\n", "warmup_epochs"),
        ("optim:\n  min_lr_ratio: 2\n", "min_lr_ratio"),
        ("train:\n  accum_steps: 0\n", "accum_steps"),
    ],
)
def test_invalid_stage_4_values_are_rejected(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_yaml(tmp_path, text))


def test_the_recipe_config_has_an_aug_section():
    cfg = load_config(RECIPE_CONFIG)
    assert cfg.aug is not None
    assert cfg.aug.scale == [0.6, 1.0] and cfg.aug.mixes
    assert load_config(SHIPPED_CONFIG).aug is None


def test_an_unknown_aug_key_fails_loudly(tmp_path):
    with pytest.raises(ConfigKeyError):
        load_config(write_yaml(tmp_path, "aug:\n  mixup: 0.2\n"))


@pytest.mark.parametrize(
    "text, match",
    [
        ("aug:\n  scale: [0.9, 0.5]\n", "scale"),
        ("aug:\n  scale: [0.5, 1.5]\n", "scale"),
        ("aug:\n  ratio: [1.0]\n", "ratio"),
        ("aug:\n  hflip: 1.5\n", "hflip"),
        ("aug:\n  mixup_alpha: -1\n", "mixup_alpha"),
        ("aug:\n  label_smoothing: 1.0\n", "label_smoothing"),
        ("aug:\n  rand_augment: m9\n", "rand_augment"),
    ],
)
def test_invalid_aug_values_are_rejected(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_yaml(tmp_path, text))


def test_a_bare_aug_section_switches_nothing_on(tmp_path):
    aug = load_config(write_yaml(tmp_path, "aug: {}\n")).aug
    assert aug is not None
    assert (aug.hflip, aug.vflip, aug.scale, aug.rand_augment) == (0.0, 0.0, [1.0, 1.0], None)
    assert (aug.mixup_alpha, aug.cutmix_alpha, aug.label_smoothing, aug.mixes) == (0, 0, 0, False)


def test_the_recipe_restricts_randaugment_to_eleven_ops():
    ops = load_config(RECIPE_CONFIG).aug.rand_ops
    assert len(ops) == 11 and "Invert" not in ops and "ColorIncreasing" in ops


@pytest.mark.parametrize(
    "ops, match",
    [
        ("[Sepia]", "unknown RandAugment op"),
        ("[]", "must not be empty"),
        ("[Rotate, Rotate]", "repeats"),
    ],
)
def test_bad_rand_ops_fail_at_load(tmp_path, ops, match):
    text = f"aug:\n  rand_augment: rand-m7-mstd0.5-inc1\n  rand_ops: {ops}\n"
    with pytest.raises(ValueError, match=match):
        load_config(write_yaml(tmp_path, text))


def test_rand_ops_without_rand_augment_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="rand_augment"):
        load_config(write_yaml(tmp_path, "aug:\n  rand_ops: [Rotate]\n"))


def test_the_recipe_turns_ema_on():
    assert load_config(RECIPE_CONFIG).train.ema_decay == 0.98
    assert load_config(SHIPPED_CONFIG).train.ema_decay is None


@pytest.mark.parametrize("decay", ["1.0", "-0.1"])
def test_an_out_of_range_ema_decay_is_rejected(tmp_path, decay):
    with pytest.raises(ValueError, match="ema_decay"):
        load_config(write_yaml(tmp_path, f"train:\n  ema_decay: {decay}\n"))


# --- Stage 5: inherit:, input_size, train.probe -------------------------------------------------


def test_inherit_merges_the_child_on_top_of_its_base(tmp_path):
    base = write_yaml(tmp_path, "batch_size: 16\nseed: 3\n")
    child = tmp_path / "sub" / "child.yaml"
    child.parent.mkdir()
    child.write_text(f"inherit: ../{base.name}\nseed: 7\n", encoding="utf-8")
    cfg = load_config(child)
    assert (cfg.batch_size, cfg.seed) == (16, 7)


def test_inherit_cycle_and_missing_base_raise(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("inherit: b.yaml\n", encoding="utf-8")
    b.write_text("inherit: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_config(a)
    missing = tmp_path / "m.yaml"
    missing.write_text("inherit: nowhere.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no such file"):
        load_config(missing)


def test_inherit_still_rejects_unknown_keys_and_legacy_clashes(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("optim:\n  lr: 0.001\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("inherit: base.yaml\nlearning_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(ConfigKeyError):
        load_config(child)
    child.write_text("inherit: base.yaml\nlr: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be set together with optim"):
        load_config(child)


def test_probe_needs_an_optim_section_and_input_size_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="train.probe needs an optim"):
        load_config(write_yaml(tmp_path, "train:\n  probe: true\n"))
    assert load_config(RECIPE_CONFIG, ["train.probe=true"]).train.probe is True
    assert load_config(RECIPE_CONFIG).input_size is None
    with pytest.raises(ValueError, match="input_size"):
        load_config(RECIPE_CONFIG, ["input_size=0"])
