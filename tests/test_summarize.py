"""`pcbi summarize`: row labels, config filters and the Δ-vs-baseline columns (no W&B needed)."""

import pytest

from pcbi.cli import expand_multi_value_flags
from pcbi.eval.summarize import (
    NO_OPTION,
    RunMetrics,
    format_table,
    matches,
    parse_filters,
    row_label,
)


def metrics(group, option, seed, macro, auroc=0.9):
    return RunMetrics(f"{group}-{option}-{seed}", option, seed, macro, 0.9, auroc, 0.3, group)


def table_rows(table):
    """The body of a markdown table as lists of cells."""
    return [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]


def test_row_label_names_the_ablation_options_and_falls_back_to_the_raw_option():
    assert row_label("s4_recipe", NO_OPTION) == "s4_recipe · full"
    assert row_label("s4_recipe", "train.ema_decay=null") == "s4_recipe · no EMA"
    assert row_label("s4_recipe", "aug.rand_augment=null, aug.rand_ops=null") == (
        "s4_recipe · no RandAugment"
    )
    assert row_label("s3_imbalance", "imbalance.mode=class_weighted_loss") == (
        "s3_imbalance · class_weighted_loss"
    )
    assert row_label("x", "optim.lr=0.001") == "x · optim.lr=0.001"


def test_parse_filters_reads_values_as_yaml():
    assert parse_filters(["imbalance.mode=class_weighted_loss", "aug=null", "optim.lr=0.0"]) == [
        ("imbalance.mode", "class_weighted_loss"),
        ("aug", None),
        ("optim.lr", 0.0),
    ]
    with pytest.raises(ValueError, match="key=value"):
        parse_filters(["imbalance.mode"])


def test_matches_walks_nested_configs_and_rejects_missing_keys():
    config = {"imbalance": {"mode": "class_weighted_loss"}, "aug": None, "seed": 1}
    assert matches(config, [("imbalance.mode", "class_weighted_loss")])
    assert matches(config, [("aug", None), ("seed", 1)])
    assert not matches(config, [("imbalance.mode", "none")])
    assert not matches(config, [("optim.lr", 0.001)])  # missing key
    assert not matches(config, [("imbalance.mode.x", "y")])  # walks into a string
    assert matches(config, [])


def test_table_orders_groups_as_given_and_measures_delta_against_full():
    rows = [
        metrics("s4_recipe", "optim.layer_decay=null", 0, 0.74),
        metrics("s4_recipe", "optim.layer_decay=null", 1, 0.76),
        metrics("s4_recipe", NO_OPTION, 0, 0.68),
        metrics("s4_recipe", NO_OPTION, 1, 0.72),
        metrics("s3_imbalance", "imbalance.mode=class_weighted_loss", 0, 0.70),
        metrics("s3_imbalance", "imbalance.mode=class_weighted_loss", 1, 0.70),
    ]
    table, notes = format_table(rows, ["s3_imbalance", "s4_recipe"])
    header = table.splitlines()[0]
    assert header.startswith("| config | seeds |")
    assert header.endswith("| Δ macro recall vs full | max std |")
    body = table_rows(table)
    assert [r[0] for r in body] == [
        "s3_imbalance · class_weighted_loss",
        "s4_recipe · full",
        "s4_recipe · no LLRD",
    ]
    # full: mean 0.70, std 0.0283; no LLRD: mean 0.75, std 0.0141; s3: mean 0.70, std 0.
    assert body[0][-2:] == ["+0.000", "0.028"]
    assert body[1][-2:] == ["—", "—"]
    assert body[2][-2:] == ["+0.050", "0.028"]
    assert notes == []


def test_delta_metric_and_missing_baseline():
    rows = [
        metrics("g", NO_OPTION, 0, 0.5, auroc=0.90),
        metrics("g", NO_OPTION, 1, 0.5, auroc=0.92),
        metrics("g", "aug=null", 0, 0.4, auroc=0.80),
        metrics("g", "aug=null", 1, 0.4, auroc=0.84),
    ]
    table, _ = format_table(rows, ["g"], delta_metric="auroc")
    assert "Δ AUROC vs full" in table
    assert table_rows(table)[1][-2:] == ["-0.090", "0.028"]

    table, notes = format_table(rows, ["g"], baseline="nope")
    assert "Δ" not in table
    assert "nope" in notes[0]

    with pytest.raises(ValueError, match="unknown metric"):
        format_table(rows, ["g"], delta_metric="accuracy")


def test_single_seed_rows_have_a_delta_but_no_spread():
    rows = [metrics("g", NO_OPTION, 0, 0.5), metrics("g", NO_OPTION, 1, 0.6),
            metrics("g", "aug=null", 0, 0.4)]
    table, _ = format_table(rows, ["g"])
    assert table_rows(table)[1][-2:] == ["-0.150", "—"]


def test_two_full_rows_use_the_last_groups_and_say_so():
    rows = [metrics("a", NO_OPTION, 0, 0.5), metrics("b", NO_OPTION, 0, 0.6)]
    table, notes = format_table(rows, ["a", "b"])
    assert table_rows(table)[0][-2] == "-0.100"
    assert table_rows(table)[1][-2] == "—"
    assert "b · full" in notes[0]


def test_baseline_can_be_named_by_full_label():
    rows = [metrics("a", NO_OPTION, 0, 0.5), metrics("b", NO_OPTION, 0, 0.6)]
    table, notes = format_table(rows, ["a", "b"], baseline="a · full")
    assert table_rows(table)[1][-2] == "+0.100"
    assert notes == []


def test_multi_value_flags_expand_to_the_repeated_form():
    argv = ["summarize", "--group", "s3_imbalance", "s4_recipe", "--filter", "imbalance.mode=x",
            "--project", "p"]
    assert expand_multi_value_flags(argv) == [
        "summarize", "--group", "s3_imbalance", "--group", "s4_recipe",
        "--filter", "imbalance.mode=x", "--project", "p",
    ]
    argv = ["compare-curves", "--runs", "a", "b", "--keys", "val/loss", "train/loss"]
    assert expand_multi_value_flags(argv) == [
        "compare-curves", "--runs", "a", "--runs", "b",
        "--keys", "val/loss", "--keys", "train/loss",
    ]
    untouched = ["train", "--config", "c.yaml", "--group=s4", "--max-steps", "3"]
    assert expand_multi_value_flags(untouched) == untouched
