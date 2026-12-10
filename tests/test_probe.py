"""The linear probe: `apply_probe` / `set_probe_mode` (yours) as `pcbi train` wires them."""

import timm
import torch
from torch import nn

from pcbi.train.config import OptimConfig, TrainConfig, TrainLoopConfig
from pcbi.train.loop import train_one_epoch
from pcbi.train.optim import build_optimizer
from pcbi.train.probe import apply_probe, set_probe_mode
from pcbi.train.run import apply_probe_overrides, drop_frozen_params


def resnet50():
    torch.manual_seed(0)
    return timm.create_model("resnet50", pretrained=False, num_classes=4)


def probe_config() -> TrainConfig:
    return TrainConfig(
        optim=OptimConfig(lr=5e-4, weight_decay=0.05, layer_decay=0.75),
        train=TrainLoopConfig(probe=True),
    )


def test_apply_probe_leaves_only_the_head_trainable():
    model = resnet50()
    assert apply_probe(model) == 4 * 2048 + 4
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["fc.weight", "fc.bias"]


def test_probe_overrides_force_the_probe_lr_and_no_layer_decay():
    cfg = apply_probe_overrides(probe_config())
    assert cfg.optim.lr == 1e-3
    assert cfg.optim.layer_decay is None
    assert cfg.optim.weight_decay == 0.05  # everything else is the recipe's


def test_one_probe_step_changes_only_the_head_and_keeps_batchnorm_statistics():
    model = resnet50()
    apply_probe(model)
    cfg = apply_probe_overrides(probe_config())
    optimizer = build_optimizer(model, cfg)
    drop_frozen_params(optimizer)

    in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert in_optimizer == {id(model.fc.weight), id(model.fc.bias)}

    before = {k: v.clone() for k, v in model.state_dict().items()}
    batch = (torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]), ["a", "b", "c", "d"])
    train_one_epoch(
        model, [batch], optimizer, nn.CrossEntropyLoss(), "cpu", on_train_mode=set_probe_mode
    )

    after = model.state_dict()
    changed = sorted(k for k in before if not torch.equal(before[k], after[k]))
    assert changed == ["fc.bias", "fc.weight"]  # BN running stats, counters and all other weights
    assert not model.bn1.training  # set_probe_mode ran after train_one_epoch's model.train()
    assert model.fc.training
