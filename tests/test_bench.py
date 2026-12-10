"""`pcbi bench`: bench configs, job expansion, and resuming past finished runs (W&B mocked)."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from pcbi.train import bench as bench_mod
from pcbi.train.bench import BenchJob, expand_config_paths, expand_jobs, parse_modes, run_bench
from pcbi.train.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "configs" / "bench"
RECIPE = REPO_ROOT / "configs" / "recipe_v1.yaml"
BACKBONES = {
    "resnet50": "resnet50.a1_in1k",
    "convnext_t": "convnext_tiny.fb_in1k",
    "vit_s": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "mobilevit_s": "mobilevit_s.cvnets_in1k",
}


@pytest.mark.parametrize(("stem", "model"), BACKBONES.items())
def test_bench_configs_differ_from_the_recipe_only_in_model_and_input_size(stem, model):
    cfg = load_config(BENCH_DIR / f"{stem}.yaml")
    recipe = load_config(RECIPE)
    assert cfg.model == model
    assert cfg.input_size == 224
    assert dataclasses.replace(cfg, model=recipe.model, input_size=None) == recipe


def test_glob_expansion_and_backbone_names():
    paths = expand_config_paths([str(BENCH_DIR / "*.yaml")])
    assert sorted(p.stem for p in paths) == sorted(BACKBONES)
    with pytest.raises(ValueError, match="matches no file"):
        expand_config_paths([str(BENCH_DIR / "*.nope")])
    with pytest.raises(ValueError, match="no such file"):
        expand_config_paths(["configs/bench/missing.yaml"])


def test_modes():
    assert parse_modes(["ft,probe"]) == ["ft", "probe"]
    assert parse_modes(["probe", "ft"]) == ["probe", "ft"]
    with pytest.raises(ValueError, match="unknown mode"):
        parse_modes(["finetune"])


def test_jobs_are_seed_major_with_labels_overrides_and_checkpoints():
    a, b = Path("bench/a.yaml"), Path("bench/b.yaml")
    jobs = expand_jobs([a, b], ["ft", "probe"], [0, 1])
    assert [(j.label, j.seed) for j in jobs[:4]] == [
        ("a/ft", 0), ("a/probe", 0), ("b/ft", 0), ("b/probe", 0),
    ]
    assert len(jobs) == 8
    assert BenchJob(a, "probe", 1).overrides == ["seed=1", "train.probe=true"]
    assert [j.checkpoint for j in jobs if j.checkpoint] == ["ckpt-a", "ckpt-b"]  # seed 0, ft only


def test_probe_override_loads_through_the_schema():
    path = BENCH_DIR / "vit_s.yaml"
    cfg = load_config(path, BenchJob(path, "probe", 2).overrides)
    assert cfg.train.probe is True and cfg.seed == 2


def test_bench_skips_finished_jobs_and_runs_the_rest(tmp_path):
    jobs = expand_jobs([Path("x/vit_s.yaml"), Path("x/swin_t.yaml")], ["ft", "probe"], [0, 1])
    configs = {job: f"cfg-{job.label}-{job.seed}" for job in jobs}
    calls = []

    def fake_train(cfg, manifest, crops_dir, out_dir, **kwargs):
        calls.append((cfg, kwargs))
        if cfg == "cfg-swin_t/probe-1":
            raise RuntimeError("boom")
        return tmp_path / cfg

    result = run_bench(
        jobs, configs, {("vit_s/ft", 0), ("swin_t/ft", 1)}, fake_train,
        manifest=tmp_path / "m.csv", crops_dir=tmp_path, out_dir=tmp_path, group="g",
        echo=lambda _: None,
    )

    assert [(j.label, j.seed) for j in result.skipped] == [("vit_s/ft", 0), ("swin_t/ft", 1)]
    assert len(result.ran) == 5 and len(result.failed) == 1
    by_cfg = {cfg: kwargs for cfg, kwargs in calls}
    assert "cfg-vit_s/ft-0" not in by_cfg
    swin_ft0 = by_cfg["cfg-swin_t/ft-0"]
    assert swin_ft0["run_label"] == "swin_t/ft"
    assert swin_ft0["tags"] == ["swin_t", "ft"]
    assert swin_ft0["group"] == "g"
    assert swin_ft0["checkpoint"] == "ckpt-swin_t"
    assert by_cfg["cfg-swin_t/probe-0"]["checkpoint"] is None
    assert by_cfg["cfg-vit_s/ft-1"]["checkpoint"] is None


def test_a_max_steps_bench_publishes_no_checkpoint(tmp_path):
    jobs = [BenchJob(Path("x/vit_s.yaml"), "ft", 0)]
    seen = {}

    def fake_train(cfg, *args, **kwargs):
        seen.update(kwargs)
        return tmp_path

    run_bench(jobs, {jobs[0]: "cfg"}, set(), fake_train, manifest=tmp_path, crops_dir=tmp_path,
              out_dir=tmp_path, group="g", max_steps=2, echo=lambda _: None)
    assert seen["checkpoint"] is None


def test_finished_jobs_reads_full_length_finished_runs(monkeypatch):
    runs = [
        SimpleNamespace(state="finished", config={"run_label": "vit_s/ft", "seed": 0}),
        SimpleNamespace(state="running", config={"run_label": "vit_s/ft", "seed": 1}),
        SimpleNamespace(state="finished", config={"run_label": "swin_t/probe", "seed": 2,
                                                  "max_steps": 3}),  # a smoke run
        SimpleNamespace(state="finished", config={"seed": 0}),  # not a bench run
        SimpleNamespace(state="finished", config={"run_label": "swin_t/ft", "seed": 1}),
    ]
    seen = {}

    class FakeApi:
        default_entity = "me"

        def runs(self, path, filters):
            seen["path"], seen["filters"] = path, filters
            return runs

    import wandb

    monkeypatch.setattr(wandb, "Api", FakeApi)
    assert bench_mod.finished_jobs("s5_bench", "pcb-inspector") == {
        ("vit_s/ft", 0), ("swin_t/ft", 1),
    }
    assert seen == {"path": "me/pcb-inspector", "filters": {"group": "s5_bench"}}
