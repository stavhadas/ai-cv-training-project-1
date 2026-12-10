"""Stage 5: `pcbi bench` — every (backbone, mode, seed) of the benchmark, resumable.

One config per backbone (``configs/bench/<backbone>.yaml``: the frozen ``recipe_v1`` with only the
model and the input size set), two modes and a few seeds: 5 × 2 × 3 = 30 runs in one W&B group.

- **Modes.** ``ft`` fine-tunes the whole network with the recipe. ``probe`` sets ``train.probe``:
  only the classifier head trains (`pcbi.train.probe`), at ``optim.lr=1e-3`` without layer-wise
  decay (`pcbi.train.run.apply_probe_overrides`). That LR difference is a confound to report.
- **Order.** Seed-major, like `pcbi sweep`: every backbone × mode runs on seed 0 before any runs on
  seed 1, so a job that stops early still compares all of them, on fewer seeds.
- **Resume.** Before starting, the finished runs of the group are read from W&B once, by
  ``(run_label, seed)`` with ``run_label = "<backbone>/<mode>"``, and those jobs are skipped. A
  Kaggle job that timed out is resumed by running the same command again. Runs made with
  ``--max-steps`` never count as finished, so a smoke test cannot hide a real run.
- **Checkpoints.** Seed 0 of each backbone in ``ft`` mode saves its final (EMA) weights as the W&B
  artifact ``ckpt-<backbone>``, type ``model``: Stage 6 times these, Stage 8 ships one.
"""

from __future__ import annotations

import glob
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_GROUP = "s5_bench"
MODES = ("ft", "probe")
CHECKPOINT_SEED = 0


@dataclass(frozen=True)
class BenchJob:
    config: Path
    mode: str
    seed: int

    @property
    def backbone(self) -> str:
        return self.config.stem

    @property
    def label(self) -> str:
        return f"{self.backbone}/{self.mode}"

    @property
    def overrides(self) -> list[str]:
        return [f"seed={self.seed}", f"train.probe={'true' if self.mode == 'probe' else 'false'}"]

    @property
    def checkpoint(self) -> str | None:
        """The artifact name for the one run per backbone that keeps its weights."""
        if self.mode == "ft" and self.seed == CHECKPOINT_SEED:
            return f"ckpt-{self.backbone}"
        return None


def expand_config_paths(items: list[str]) -> list[Path]:
    """Paths as given, with ``*`` / ``?`` patterns expanded here (Windows ``cmd`` does not).

    Raises:
        ValueError: a pattern matches nothing, a path does not exist, or two configs share a stem
            (the stem is the backbone name, so it must be unique).
    """
    paths: list[Path] = []
    for item in items:
        if any(ch in item for ch in "*?["):
            matches = sorted(glob.glob(item))
            if not matches:
                raise ValueError(f"--configs: {item!r} matches no file.")
            paths.extend(Path(m) for m in matches)
        else:
            path = Path(item)
            if not path.is_file():
                raise ValueError(f"--configs: no such file {item!r}.")
            paths.append(path)
    unique = list(dict.fromkeys(paths))
    stems = [p.stem for p in unique]
    clashes = sorted({s for s in stems if stems.count(s) > 1})
    if clashes:
        raise ValueError(f"--configs: backbone name(s) {clashes} appear in more than one config.")
    if not unique:
        raise ValueError("--configs: give at least one config.")
    return unique


def parse_modes(raw: list[str]) -> list[str]:
    """``["ft,probe"]`` or ``["ft", "probe"]`` -> ``["ft", "probe"]``."""
    modes = [m.strip() for chunk in raw for m in chunk.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"--modes: unknown mode(s) {unknown}; expected {', '.join(MODES)}.")
    if not modes:
        raise ValueError("--modes: give at least one mode.")
    return list(dict.fromkeys(modes))


def expand_jobs(configs: list[Path], modes: list[str], seeds: list[int]) -> list[BenchJob]:
    """Seed-major: all configs × modes for the first seed, then the next seed."""
    return [BenchJob(c, m, s) for s in seeds for c in configs for m in modes]


def finished_jobs(group: str, project: str, entity: str | None = None) -> set[tuple[str, int]]:
    """``(run_label, seed)`` of every finished, full-length run in the W&B group."""
    import wandb

    api = wandb.Api()
    entity = entity or api.default_entity
    done = set()
    for run in api.runs(f"{entity}/{project}", filters={"group": group}):
        config = dict(run.config)
        if run.state != "finished" or config.get("max_steps") is not None:
            continue
        label, seed = config.get("run_label"), config.get("seed")
        if label is not None and seed is not None:
            done.add((str(label), int(seed)))
    return done


@dataclass
class BenchResult:
    ran: list[BenchJob] = field(default_factory=list)
    skipped: list[BenchJob] = field(default_factory=list)
    failed: list[tuple[BenchJob, str]] = field(default_factory=list)


def run_bench(
    jobs: list[BenchJob],
    configs: dict[BenchJob, object],
    finished: set[tuple[str, int]],
    train_fn: Callable[..., Path],
    *,
    manifest: Path,
    crops_dir: Path,
    out_dir: Path,
    group: str,
    use_wandb: bool = True,
    max_steps: int | None = None,
    echo: Callable[[str], None] = print,
) -> BenchResult:
    """Run every job not in `finished`, one after another; a failed run does not stop the rest.

    `configs` maps each job to its already loaded and validated `TrainConfig`. `train_fn` is
    `pcbi.train.run.run_training` (a parameter so tests can stand in for it).
    """
    result = BenchResult()
    for i, job in enumerate(jobs, 1):
        if (job.label, job.seed) in finished:
            echo(f"[{i}/{len(jobs)}] skip {job.label} seed {job.seed}: finished in W&B")
            result.skipped.append(job)
            continue
        echo(f"\n===== [{i}/{len(jobs)}] {job.label} seed {job.seed} =====")
        # A --max-steps smoke run must not publish weights under the real checkpoint name.
        checkpoint = job.checkpoint if max_steps is None else None
        try:
            run_dir = train_fn(
                configs[job],
                manifest,
                crops_dir,
                out_dir,
                use_wandb=use_wandb,
                max_steps=max_steps,
                group=group,
                tags=[job.backbone, job.mode],
                run_label=job.label,
                checkpoint=checkpoint,
            )
            echo(f"wrote {run_dir}")
            result.ran.append(job)
        except Exception as exc:  # noqa: BLE001 - one bad run must not cost the rest of the bench
            echo(f"{job.label} seed {job.seed} failed: {type(exc).__name__}: {exc}")
            result.failed.append((job, f"{type(exc).__name__}: {exc}"))
    return result
