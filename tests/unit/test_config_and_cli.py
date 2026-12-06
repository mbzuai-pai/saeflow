"""Configuration schema, IO, sweeps, and the CLI surface."""

from __future__ import annotations

import pytest
import yaml

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.cli.main import build_parser, main
from saeflow.config.io import apply_overrides, parse_override
from saeflow.config.schema import SCHEMA_VERSION
from saeflow.config.sweep import SweepSpec


def test_nested_dataclasses_are_parsed():
    config = sf.RunConfig.from_dict(
        {
            "name": "x",
            "saes": [{"name": "a", "sae": {"class": "TopKSAE", "k": 4}}],
            "runtime": {"mode": "async", "queue_depth": 4},
        }
    )
    assert isinstance(config.saes[0], sf.SAEConfig)
    assert isinstance(config.runtime, sf.RuntimeConfig)
    assert config.runtime.queue_depth == 4


def test_round_trip_is_lossless():
    config = sf.RunConfig(name="x", saes=[sf.SAEConfig(name="a")])
    assert sf.RunConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_unknown_keys_are_rejected_with_suggestions():
    with pytest.raises(ConfigError, match="valid keys are"):
        sf.RunConfig.from_dict({"nmae": "typo"})


def test_duplicate_trainer_names_are_rejected():
    with pytest.raises(ConfigError, match="duplicate SAE trainer name"):
        sf.RunConfig.from_dict({"saes": [{"name": "a"}, {"name": "a"}]})


def test_future_schema_version_is_rejected():
    with pytest.raises(ConfigError, match="newer than the supported"):
        sf.RunConfig.from_dict({"schema_version": SCHEMA_VERSION + 1})


def test_run_dir_is_derived_from_name():
    assert sf.RunConfig(name="demo", output_dir="runs/").run_dir == "runs/demo"


def test_overrides_parse_yaml_values():
    path, value = parse_override("saes.0.lr=1e-4")
    assert path == ["saes", 0, "lr"]
    assert value == pytest.approx(1e-4)
    assert parse_override("runtime.max_steps=null")[1] is None
    assert parse_override("runtime.strict=true")[1] is True


def test_overrides_apply_to_nested_lists():
    data = {"saes": [{"lr": 1.0}, {"lr": 2.0}]}
    apply_overrides(data, ["saes.1.lr=9.0"])
    assert data["saes"][1]["lr"] == 9.0


def test_override_without_equals_is_rejected():
    with pytest.raises(ConfigError, match=r"dotted\.key=value"):
        parse_override("nonsense")


def test_load_and_save_round_trip(tmp_path):
    config = sf.RunConfig(name="x", saes=[sf.SAEConfig(name="a")])
    for suffix in (".yaml", ".json"):
        path = sf.save_config(config, tmp_path / f"c{suffix}")
        assert sf.load_config(path).to_dict() == config.to_dict()


def test_load_config_applies_overrides(tmp_path):
    path = sf.save_config(
        sf.RunConfig(name="x", saes=[sf.SAEConfig(name="a")]), tmp_path / "c.yaml"
    )
    config = sf.load_config(path, overrides=["seed=7", "saes.0.batch_size=1024"])
    assert (config.seed, config.saes[0].batch_size) == (7, 1024)


def test_missing_config_file():
    with pytest.raises(ConfigError, match="config file not found"):
        sf.load_config("/nonexistent/config.yaml")


# -- sweeps --------------------------------------------------------------------


def test_grid_sweep_expands_to_the_product():
    spec = SweepSpec(
        base={"name": "demo", "saes": [{"name": "a"}]},
        grid={"saes.0.lr": [1e-4, 3e-4], "seed": [0, 1]},
    )
    configs = sf.expand_sweep(spec)
    assert len(configs) == 4
    assert [c.name for c in configs] == [f"demo-{i:03d}" for i in range(4)]
    assert {(c.saes[0].lr, c.seed) for c in configs} == {(1e-4, 0), (1e-4, 1), (3e-4, 0), (3e-4, 1)}


def test_sweep_members_record_their_overrides():
    spec = SweepSpec(base={"name": "d", "saes": [{"name": "a"}]}, grid={"seed": [5]})
    assert "seed=5" in sf.expand_sweep(spec)[0].notes


def test_random_sweep_samples_deterministically():
    kwargs = {
        "base": {"name": "d", "saes": [{"name": "a"}]},
        "grid": {"seed": list(range(20))},
        "strategy": "random",
        "num_samples": 4,
        "seed": 3,
    }
    first = [c.seed for c in sf.expand_sweep(SweepSpec(**kwargs))]
    second = [c.seed for c in sf.expand_sweep(SweepSpec(**kwargs))]
    assert first == second
    assert len(first) == 4


def test_explicit_trials_are_supported():
    spec = SweepSpec(
        base={"name": "d", "saes": [{"name": "a"}]},
        trials=[{"seed": 1}, {"seed": 2}],
    )
    assert [c.seed for c in sf.expand_sweep(spec)] == [1, 2]


def test_empty_sweep_is_rejected():
    with pytest.raises(ConfigError, match="non-empty"):
        SweepSpec(base={})


def test_load_sweep_requires_the_section(tmp_path):
    path = tmp_path / "plain.yaml"
    path.write_text(yaml.safe_dump({"name": "demo"}))
    with pytest.raises(ConfigError, match="no 'sweep' section"):
        sf.load_sweep(path)


# -- CLI -----------------------------------------------------------------------


def test_parser_exposes_every_command():
    parser = build_parser()
    for command in ("train", "sweep", "autotune", "eval", "info"):
        assert parser.parse_args([command, "c.yaml"] if command != "info" else [command])


def test_info_command_runs(capsys):
    assert main(["info"]) == 0
    assert "saeflow" in capsys.readouterr().out


def test_sweep_dry_run_lists_members(tmp_path, capsys):
    path = tmp_path / "sweep.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "demo",
                "saes": [{"name": "a"}],
                "sweep": {"grid": {"seed": [0, 1, 2]}},
            }
        )
    )
    assert main(["sweep", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "3 member(s)" in out
    assert "demo-002" in out


def test_cli_reports_config_errors_as_exit_code_two(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"unknown_key": 1}))
    assert main(["train", str(path)]) == 2


def test_override_parses_exponent_notation_without_a_decimal_point():
    # YAML 1.1 returns the string "1e-4" here; a stringified learning rate
    # would otherwise reach the optimizer and fail far from its cause.
    assert parse_override("lr=1e-4")[1] == pytest.approx(1e-4)
    assert parse_override("lr=3E5")[1] == pytest.approx(3e5)
    assert parse_override("steps=1000")[1] == 1000
    assert parse_override("mode=async")[1] == "async"
    assert parse_override("name=1e-4-run")[1] == "1e-4-run"
