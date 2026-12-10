"""Stage 2: the minimal experiment config, loaded strictly.

The YAML holds only what changes between experiments. It grows in later stages, and only when
something needs a new key.

**Unknown keys fail loudly.** The schema below is an OmegaConf structured config, so merging a YAML
into it raises on any key the schema doesn't declare — a typo like ``learning_rate`` or
``imbalence`` is an error at load time, not a silently ignored setting that costs a Kaggle run.
Values are checked too (an unknown optimizer or imbalance mode, a non-positive lr), so a bad value
fails here rather than three layers into training.

**Stage 4: the ``optim:`` section switches the recipe.** Without it, a config trains exactly as in
Stages 2-3: the top-level ``optimizer`` (SGD with momentum, or Adam) at a constant ``lr`` for
``epochs``. With it, training uses AdamW with optional layer-wise LR decay and a warmup + cosine
schedule (`pcbi.train.optim`), and ``optim.lr`` / ``optim.epochs`` are the values that count. A
config may not set both: top-level ``lr``, ``epochs`` or ``optimizer`` next to ``optim:`` is
rejected, so there is never a question of which one won. The ``train:`` section (AMP, gradient
accumulation) applies to either path; its defaults are the Stage 2 loop.

**Stage 5: ``inherit:``, ``input_size`` and ``train.probe``.** A YAML may start with
``inherit: <path>`` (relative to that YAML): the named file is loaded first and this one is merged
on top, so ``configs/bench/*.yaml`` restate only what differs from ``configs/recipe_v1.yaml``.
``input_size`` fixes the square input size (``null``: the backbone's pretrained size).
``train.probe`` trains only the classifier head (a linear probe, `pcbi.train.probe`).

`ImbalanceConfig` is exactly the ``imbalance:`` section `pcbi.train.imbalance` expects, so a caller
passes ``dataclasses.asdict(cfg.imbalance)`` straight to `build_criterion` / `build_sampler`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from pcbi.train.imbalance import MODES, WEIGHT_SCHEMES

OPTIMIZERS = ("sgd", "adam")


@dataclass
class ImbalanceConfig:
    mode: str = "none"
    weight_scheme: str = "inverse_freq"
    beta: float = 0.999


@dataclass
class OptimConfig:
    """AdamW + warmup-cosine. The defaults are a constant LR with no weight decay or LLRD."""

    lr: float = 5e-4
    weight_decay: float = 0.0
    layer_decay: float | None = None  # null: every param group gets the same LR
    warmup_epochs: int = 0
    epochs: int = 10
    min_lr_ratio: float = 1.0  # final LR / peak LR; 1.0 means no decay at all

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError(f"optim.lr must be positive, got {self.lr}.")
        if self.weight_decay < 0:
            raise ValueError(f"optim.weight_decay must be non-negative, got {self.weight_decay}.")
        if self.layer_decay is not None and not 0 < self.layer_decay <= 1:
            raise ValueError(
                f"optim.layer_decay must be in (0, 1] or null, got {self.layer_decay}."
            )
        if self.epochs < 1:
            raise ValueError(f"optim.epochs must be at least 1, got {self.epochs}.")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(
                f"optim.warmup_epochs must be in [0, optim.epochs), got {self.warmup_epochs}."
            )
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError(f"optim.min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}.")


@dataclass
class TrainLoopConfig:
    """How `train_one_epoch` runs: fp16 autocast, micro-batches per step, and the weight EMA."""

    amp: bool = False
    accum_steps: int = 1
    ema_decay: float | None = None  # EMA of the weights (`pcbi.train.ema`); null = off
    probe: bool = False  # linear probe: only the classifier head trains (`pcbi.train.probe`)

    def __post_init__(self) -> None:
        if self.accum_steps < 1:
            raise ValueError(f"train.accum_steps must be at least 1, got {self.accum_steps}.")
        if self.ema_decay is not None and not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"train.ema_decay must be in [0, 1) or null, got {self.ema_decay}.")


@dataclass
class AugConfig:
    """Train-side augmentation (`pcbi.data.augment`). Absent: train on the eval pipeline.

    Every key defaults to off, so each augmentation is switched on explicitly in the YAML.
    """

    rand_augment: str | None = None  # a timm RandAugment string, e.g. "rand-m7-mstd0.5-inc1"
    # RandAugment's op list; null = timm's default for the string. Once given, timm ignores the
    # string's `inc` flag, so with inc1 list the `*Increasing` names (ColorIncreasing, ...).
    rand_ops: list[str] | None = None
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0])  # crop area; [1, 1] = no crop
    ratio: list[float] = field(default_factory=lambda: [1.0, 1.0])  # crops are square: keep them
    hflip: float = 0.0  # flip probabilities
    vflip: float = 0.0
    mixup_alpha: float = 0.0  # 0 = off
    cutmix_alpha: float = 0.0  # 0 = off
    mix_prob: float = 1.0  # chance a batch is mixed at all
    switch_prob: float = 0.5  # with both on: chance of CutMix instead of Mixup
    label_smoothing: float = 0.0

    def __post_init__(self) -> None:
        for name, low_bound, high_bound in (("scale", 0.0, 1.0), ("ratio", 0.0, None)):
            pair = list(getattr(self, name))
            if len(pair) != 2 or not low_bound < pair[0] <= pair[1]:
                raise ValueError(
                    f"aug.{name} must be [low, high] with 0 < low <= high, got {pair}."
                )
            if high_bound is not None and pair[1] > high_bound:
                raise ValueError(f"aug.{name} must not exceed {high_bound}, got {pair}.")
        for name in ("hflip", "vflip", "mix_prob", "switch_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"aug.{name} must be in [0, 1], got {getattr(self, name)}.")
        for name in ("mixup_alpha", "cutmix_alpha"):
            if getattr(self, name) < 0:
                raise ValueError(f"aug.{name} must be non-negative, got {getattr(self, name)}.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"aug.label_smoothing must be in [0, 1), got {self.label_smoothing}.")
        if self.rand_augment is not None and not self.rand_augment.startswith("rand-"):
            raise ValueError(
                f"aug.rand_augment must be a timm RandAugment string starting with 'rand-', "
                f"got {self.rand_augment!r}."
            )
        if self.rand_ops is not None:
            self._check_rand_ops(list(self.rand_ops))

    def _check_rand_ops(self, ops: list[str]) -> None:
        from timm.data.auto_augment import _RAND_INCREASING_TRANSFORMS, _RAND_TRANSFORMS

        if self.rand_augment is None:
            raise ValueError("aug.rand_ops needs aug.rand_augment: an op list without RandAugment.")
        if not ops:
            raise ValueError("aug.rand_ops must not be empty; use null for timm's default list.")
        if len(set(ops)) != len(ops):
            raise ValueError(f"aug.rand_ops repeats an op: {ops}.")
        valid = list(dict.fromkeys([*_RAND_TRANSFORMS, *_RAND_INCREASING_TRANSFORMS]))
        unknown = [op for op in ops if op not in valid]
        if unknown:
            raise ValueError(
                f"aug.rand_ops: unknown RandAugment op(s) {unknown}; valid: {', '.join(valid)}."
            )

    @property
    def mixes(self) -> bool:
        """Whether batches are mixed (Mixup or CutMix), i.e. whether targets become soft."""
        return self.mixup_alpha > 0 or self.cutmix_alpha > 0


# Top-level keys that `optim:` replaces; setting both is ambiguous.
LEGACY_OPTIM_KEYS = ("optimizer", "lr", "epochs")


@dataclass
class TrainConfig:
    model: str = "resnet50.a1_in1k"
    optimizer: str = "sgd"
    lr: float = 0.01
    epochs: int = 10
    batch_size: int = 32
    imbalance: ImbalanceConfig = field(default_factory=ImbalanceConfig)
    num_workers: int = 2
    seed: int = 0
    optim: OptimConfig | None = None  # None: the Stage 2 optimizer at a constant LR
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    aug: AugConfig | None = None  # None: the train split goes through the eval pipeline
    input_size: int | None = None  # square input size; None: the backbone's pretrained size

    def __post_init__(self) -> None:
        # Runs when OmegaConf turns the merged config back into this dataclass (`to_object`), so
        # these checks see the final, YAML-overridden values.
        if isinstance(self.optim, OptimConfig):
            # One epoch count for the loop, the scheduler and the logged config alike.
            self.epochs = self.optim.epochs
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}.")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {self.num_workers}.")
        if self.input_size is not None and self.input_size < 1:
            raise ValueError(f"input_size must be positive or null, got {self.input_size}.")
        if (
            isinstance(self.train, TrainLoopConfig)
            and self.train.probe
            and self.optim is None
        ):
            raise ValueError("train.probe needs an optim: section (the probe trains with AdamW).")
        if not 0 <= self.seed < 2**32:  # NumPy's seed range
            raise ValueError(f"seed must be in [0, 2**32), got {self.seed}.")
        if isinstance(self.imbalance, ImbalanceConfig):
            if self.imbalance.mode not in MODES:
                raise ValueError(
                    f"imbalance.mode must be one of {MODES}, got {self.imbalance.mode!r}."
                )
            if self.imbalance.weight_scheme not in WEIGHT_SCHEMES:
                raise ValueError(
                    f"imbalance.weight_scheme must be one of {WEIGHT_SCHEMES}, "
                    f"got {self.imbalance.weight_scheme!r}."
                )
            if not 0.0 <= self.imbalance.beta < 1.0:
                raise ValueError(f"imbalance.beta must be in [0, 1), got {self.imbalance.beta}.")


INHERIT_KEY = "inherit"


def load_yaml_with_inherit(path: str | Path, _seen: tuple[Path, ...] = ()):
    """The YAML at `path`, merged on top of the file its ``inherit:`` names (recursively).

    The ``inherit`` path is relative to the YAML that contains it. A cycle raises ``ValueError``.
    """
    path = Path(path).resolve()
    if path in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, path))
        raise ValueError(f"inherit: cycle in config files: {chain}")
    loaded = OmegaConf.load(path)
    base_ref = loaded.pop(INHERIT_KEY, None)
    if base_ref is None:
        return loaded
    base_path = (path.parent / str(base_ref)).resolve()
    if not base_path.is_file():
        raise ValueError(f"{path}: inherit: {base_ref} -> no such file {base_path}.")
    return OmegaConf.merge(load_yaml_with_inherit(base_path, (*_seen, path)), loaded)


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> TrainConfig:
    """Load a YAML experiment config, rejecting unknown keys and invalid values.

    `overrides` are dotted ``key=value`` strings applied on top of the YAML, e.g.
    ``imbalance.mode=none``. They go through the same schema, so a mistyped key fails the same way.
    A YAML's ``inherit: <path>`` loads that file first and merges this one on top.

    Raises:
        omegaconf.errors.ConfigKeyError: the YAML has a key the schema doesn't declare.
        omegaconf.errors.ValidationError: a value has the wrong type (e.g. ``epochs: many``).
        ValueError: a value is the right type but not an allowed one (e.g. ``optimizer: rmsprop``),
            or ``optim:`` is combined with a top-level ``lr`` / ``epochs`` / ``optimizer``.
    """
    schema = OmegaConf.structured(TrainConfig)
    loaded = load_yaml_with_inherit(path)
    dotlist = OmegaConf.from_dotlist(list(overrides))
    named = set(loaded.keys()) | set(dotlist.keys())
    if "optim" in named:
        clash = [key for key in LEGACY_OPTIM_KEYS if key in named]
        if clash:
            raise ValueError(
                f"{', '.join(clash)} cannot be set together with optim:; "
                f"use optim.lr / optim.epochs (optim: always means AdamW)."
            )
    return OmegaConf.to_object(OmegaConf.merge(schema, loaded, dotlist))
