"""Stage 3: `pcbi summarize` — one table comparing the options of a sweep, over its seeds.

Every finished run in a W&B group contributes its ``val_preds.npz``; runs are grouped by the
``sweep`` entry `pcbi sweep` wrote into their config. Per run:

- **macro recall**: the mean of the four per-class recalls, so ``insufficient`` counts as much as
  ``excess`` however few crops it has.
- **normal recall**: the fraction of good joints passed. 1 − this is the argmax false-alarm rate.
- **AUROC** of the defect score (1 − P(normal)), defect as the positive class.
- **FAR @ miss ≤ 0.10**: the false-alarm rate at the *largest* threshold whose miss rate is at most
  0.10, the operating-point rule from the worked example, read off `threshold_sweep`.

Mean ± std is over seeds, with the sample standard deviation (n − 1). With three seeds that std is
itself rough; read it as "how wide is the band", not as a precise number.

Several groups can go into one table (Stage 4: ``--group s3_imbalance s4_recipe``), and
``--filter key=value`` keeps only runs whose logged config has that value. Each row is labelled
``<group> · <short name>``: the runs record their group and ``sweep`` option but not the config
file, so `SHORT_NAMES` turns the ablation options into readable names (the raw option otherwise).

**Δ vs full** is the row's mean minus the baseline row's mean on one metric, and **max std** beside
it is the larger of the two seed stds, the noise that difference has to clear.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pcbi.data.datasets import CLASS_ORDER
from pcbi.train.loop import ValResult

MAX_MISS = 0.10
METRICS = ("macro_recall", "normal_recall", "auroc", "far_at_miss")
HEADERS = ("macro recall", "normal recall", "AUROC", f"FAR @ miss ≤ {MAX_MISS:.2f}")
METRIC_HEADERS = dict(zip(METRICS, HEADERS, strict=True))
NO_OPTION = "(no sweep option)"
BASELINE = "full"

# `option_of` strings -> row names. Stage 3's imbalance sweep and the Stage 4 ablation.
SHORT_NAMES = {
    NO_OPTION: BASELINE,
    "train.ema_decay=null": "no EMA",
    "aug.mixup_alpha=0.0": "no Mixup",
    "aug.label_smoothing=0.0": "no label smoothing",
    "aug.rand_augment=null, aug.rand_ops=null": "no RandAugment",
    "aug=null": "no augmentation",
    "optim.layer_decay=null": "no LLRD",
    "optim.warmup_epochs=0": "no warmup",
    "imbalance.mode=class_weighted_loss": "class_weighted_loss",
    "imbalance.mode=none": "imbalance none",
    "imbalance.mode=weighted_sampler": "weighted_sampler",
}


@dataclass(frozen=True)
class RunMetrics:
    run_id: str
    option: str
    seed: int | None
    macro_recall: float
    normal_recall: float
    auroc: float
    far_at_miss: float  # nan if no threshold reaches the miss-rate limit
    group: str = ""


def far_at_max_miss(scores, is_defect, max_miss: float = MAX_MISS) -> float:
    """False-alarm rate at the largest threshold whose miss rate is at most `max_miss`.

    The sweep runs largest τ first, and lowering τ only ever lowers the miss rate, so the first
    row that meets the limit is the largest threshold that does.
    """
    from pcbi.eval.product import threshold_sweep

    for _, miss, far in threshold_sweep(scores, is_defect):
        if miss <= max_miss:
            return far
    return math.nan


def run_metrics(
    result: ValResult, run_id: str, option: str, seed: int | None, group: str = ""
) -> RunMetrics:
    import torch
    from sklearn.metrics import recall_score, roc_auc_score

    from pcbi.eval.product import defect_score

    labels = result.labels
    preds = result.logits.argmax(axis=1)
    per_class = recall_score(
        labels, preds, labels=list(range(len(CLASS_ORDER))), average=None, zero_division=0
    )
    scores = defect_score(torch.from_numpy(result.logits))
    is_defect = torch.from_numpy(labels != 0)
    return RunMetrics(
        run_id=run_id,
        option=option,
        seed=seed,
        macro_recall=float(per_class.mean()),
        normal_recall=float(per_class[0]),
        auroc=float(roc_auc_score(is_defect.numpy(), scores.numpy())),
        far_at_miss=far_at_max_miss(scores, is_defect),
        group=group,
    )




def _finite(values: list[float]) -> list[float]:
    return [v for v in values if not math.isnan(v)]


def mean_std(values: list[float]) -> str:
    """``0.812 ± 0.034``; a single value has no spread to report; nan runs are dropped, counted."""
    finite = _finite(values)
    dropped = len(values) - len(finite)
    note = f" ({dropped} n/a)" if dropped else ""
    if not finite:
        return "n/a"
    if len(finite) == 1:
        return f"{finite[0]:.3f} ± —{note}"
    return f"{np.mean(finite):.3f} ± {np.std(finite, ddof=1):.3f}{note}"


def _mean(values: list[float]) -> float:
    finite = _finite(values)
    return float(np.mean(finite)) if finite else math.nan


def _std(values: list[float]) -> float:
    finite = _finite(values)
    return float(np.std(finite, ddof=1)) if len(finite) > 1 else math.nan


def option_of(config: dict) -> str:
    """The row a run belongs to: its ``run_label`` (`pcbi bench`), else its ``sweep`` option."""
    if config.get("run_label"):
        return str(config["run_label"])
    sweep = config.get("sweep") or {}
    if not sweep:
        return NO_OPTION
    return ", ".join(f"{key}={value}" for key, value in sorted(sweep.items()))


def short_name(option: str) -> str:
    return SHORT_NAMES.get(option, option)


def row_label(group: str, option: str) -> str:
    """``s4_recipe · no EMA``; without a group, just the short name."""
    return f"{group} · {short_name(option)}" if group else short_name(option)


# --- filters -------------------------------------------------------------------------------------

_MISSING = object()


def parse_filters(items: list[str] | tuple[str, ...]) -> list[tuple[str, Any]]:
    """``["imbalance.mode=class_weighted_loss", "aug=null"]`` -> ``[(key, value), ...]``.

    The value is read as YAML, so ``null``, ``0.0`` and ``true`` compare as None, a float and a
    bool, the way they sit in a run's logged config.
    """
    import yaml

    filters = []
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--filter expects key=value, got {item!r}.")
        filters.append((key.strip(), yaml.safe_load(raw)))
    return filters


def config_value(config: dict, dotted: str) -> Any:
    """``config["imbalance"]["mode"]`` for ``"imbalance.mode"``; `_MISSING` if a level is absent."""
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def matches(config: dict, filters: list[tuple[str, Any]]) -> bool:
    """True if every filter key is in `config` with that value (a missing key does not match)."""
    for key, value in filters:
        found = config_value(config, key)
        if found is _MISSING or found != value:
            return False
    return True


# --- table ---------------------------------------------------------------------------------------


def _ordered_keys(
    by_key: dict[tuple[str, str], list[RunMetrics]], groups: list[str]
) -> list[tuple[str, str]]:
    """Groups in the order given (unknown ones after), the baseline first within each group."""
    rank = {g: i for i, g in enumerate(groups)}
    return sorted(
        by_key,
        key=lambda k: (rank.get(k[0], len(rank)), k[0], short_name(k[1]) != BASELINE, k[1]),
    )


def _find_baseline(
    keys: list[tuple[str, str]], baseline: str
) -> tuple[tuple[str, str] | None, list[str]]:
    hits = [k for k in keys if baseline in (short_name(k[1]), row_label(*k), k[1])]
    if not hits:
        return None, [f"no row matches baseline {baseline!r}; the Δ columns are left out."]
    notes = []
    if len(hits) > 1:
        notes.append(
            f"{len(hits)} rows match baseline {baseline!r}; Δ is against the last group's, "
            f"{row_label(*hits[-1])}."
        )
    return hits[-1], notes


def format_table(
    rows: list[RunMetrics],
    groups: list[str] | None = None,
    baseline: str = BASELINE,
    delta_metric: str = "macro_recall",
) -> tuple[str, list[str]]:
    """A markdown table, one line per (group, option), plus notes about the baseline.

    Returns:
        ``(table, notes)``. The table has a ``config`` column, the seeds, the four metrics as
        mean ± std, then ``Δ <metric> vs <baseline>`` and ``max std`` when a baseline row exists.
        ``max std`` is the larger of the row's and the baseline's seed stds (``—`` if either has a
        single seed).
    """
    if delta_metric not in METRICS:
        raise ValueError(f"unknown metric {delta_metric!r}; expected one of {', '.join(METRICS)}.")
    by_key: defaultdict[tuple[str, str], list[RunMetrics]] = defaultdict(list)
    for row in rows:
        by_key[(row.group, row.option)].append(row)
    keys = _ordered_keys(by_key, list(groups or []))
    base_key, notes = _find_baseline(keys, baseline)

    headers = ["config", "seeds", *HEADERS]
    if base_key is not None:
        headers += [f"Δ {METRIC_HEADERS[delta_metric]} vs {baseline}", "max std"]
        base_values = [getattr(r, delta_metric) for r in by_key[base_key]]
        base_mean, base_std = _mean(base_values), _std(base_values)

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for key in keys:
        group = by_key[key]
        seeds = sorted(str(r.seed) for r in group if r.seed is not None)
        cells = [row_label(*key), f"{len(group)} ({', '.join(seeds)})"]
        cells += [mean_std([getattr(r, name) for r in group]) for name in METRICS]
        if base_key is not None:
            if key == base_key:
                cells += ["—", "—"]
            else:
                values = [getattr(r, delta_metric) for r in group]
                delta = _mean(values) - base_mean
                stds = (_std(values), base_std)
                spread = math.nan if any(map(math.isnan, stds)) else max(stds)
                cells.append("n/a" if math.isnan(delta) else f"{delta:+.3f}")
                cells.append("—" if math.isnan(spread) else f"{spread:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines), notes


# --- pulling runs --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Summary:
    table: str
    runs: int
    skipped: list[str]  # "<run id>: <reason>" for each finished run that could not be used
    filtered_out: int = 0
    per_group: dict[str, int] = field(default_factory=dict)  # group -> runs in the table
    notes: list[str] = field(default_factory=list)


def summarize_groups(
    groups: list[str],
    project: str,
    entity: str | None,
    out_dir: Path,
    filters: list[tuple[str, Any]] | None = None,
    baseline: str = BASELINE,
    delta_metric: str = "macro_recall",
) -> Summary:
    """Pull every finished run of each group that passes `filters`, and build one table.

    Raises:
        ValueError: a group has no finished runs left after filtering, or no run has predictions.
    """
    import wandb
    from pcbi.eval.artifacts import PREDS_FILE, pull_predictions
    from pcbi.eval.predictions import load_predictions

    filters = filters or []
    groups = list(dict.fromkeys(groups))  # de-duplicated, order kept
    api = wandb.Api()
    entity = entity or api.default_entity

    rows, skipped, filtered_out, per_group = [], [], 0, {}
    for group in groups:
        runs = list(api.runs(f"{entity}/{project}", filters={"group": group}))
        finished = [r for r in runs if r.state == "finished"]
        kept = [r for r in finished if matches(dict(r.config), filters)]
        filtered_out += len(finished) - len(kept)
        if not kept:
            what = " matching the filters" if finished else ""
            raise ValueError(
                f"No finished runs{what} in group {group!r} of {entity}/{project} "
                f"({len(runs)} run(s) in the group in total, {len(finished)} finished)."
            )
        per_group[group] = 0
        for run in kept:
            cached = out_dir / run.id / PREDS_FILE
            try:
                if cached.is_file():
                    path = cached
                else:
                    path = pull_predictions(run.id, out_dir, project, entity)
            except ValueError as exc:
                skipped.append(f"{run.id}: {exc}")
                continue
            option, seed = option_of(run.config), run.config.get("seed")
            rows.append(run_metrics(load_predictions(path), run.id, option, seed, group))
            per_group[group] += 1

    if not rows:
        raise ValueError(f"None of the finished runs in {', '.join(groups)} has predictions.")
    table, notes = format_table(rows, groups, baseline, delta_metric)
    return Summary(table, len(rows), skipped, filtered_out, per_group, notes)


def summarize_group(group: str, project: str, entity: str | None, out_dir: Path) -> Summary:
    """One group, no filters: the Stage 3 call."""
    return summarize_groups([group], project, entity, out_dir)
