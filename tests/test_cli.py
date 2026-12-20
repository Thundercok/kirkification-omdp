"""Tests for the unified `omdp` Typer CLI and dataset mixing."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from omdp import __version__
from omdp.cli import app
from omdp.utils.common import list_images

runner = CliRunner()


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_help_is_fast_and_lists_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("status", "config", "synthesize", "metrics", "mix", "train", "eval", "sanitize", "plot", "run", "smoke-test"):
        assert cmd in result.stdout


def test_config_validate_and_show() -> None:
    res_validate = runner.invoke(app, ["config", "validate", "--config", "config.yaml"])
    assert res_validate.exit_code == 0
    assert "Valid configuration" in res_validate.stdout

    res_show = runner.invoke(app, ["config", "show", "--config", "config.yaml"])
    assert res_show.exit_code == 0
    parsed = json.loads(res_show.stdout)
    assert parsed["project"]["seed"] == 42


def test_config_validate_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["config", "validate", "--config", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 1


def test_status_command() -> None:
    result = runner.invoke(app, ["status", "--config", "config.yaml"])
    assert result.exit_code == 0
    assert "Workspace Artifacts" in result.stdout
    assert "ML Backend Availability" in result.stdout


def test_mix_command_end_to_end(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    poisoned_dir = tmp_path / "poisoned"
    mixed_dir = tmp_path / "mixed"
    clean_dir.mkdir()
    poisoned_dir.mkdir()

    # Create tiny valid dummy image files (case-insensitive extensions) + captions
    for i in range(4):
        (clean_dir / f"clean_{i}.PNG").write_bytes(b"fake-png-bytes")
        (clean_dir / f"clean_{i}.txt").write_text(f"clean caption {i}\n", encoding="utf-8")
    for i in range(4):
        (poisoned_dir / f"poison_{i}.jpg").write_bytes(b"fake-jpg-bytes")
        (poisoned_dir / f"poison_{i}.txt").write_text(f"poison caption {i}\n", encoding="utf-8")

    assert len(list_images(clean_dir)) == 4
    assert len(list_images(poisoned_dir)) == 4

    result = runner.invoke(
        app,
        [
            "mix",
            "--config",
            "config.yaml",
            "--clean-dir",
            str(clean_dir),
            "--poisoned-dir",
            str(poisoned_dir),
            "--mixed-dir",
            str(mixed_dir),
            "--total-samples",
            "4",
            "--alpha",
            "0.0",
            "--alpha",
            "0.5",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert (mixed_dir / "mixing_summary.json").exists()

    summary = json.loads((mixed_dir / "mixing_summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 2
    assert summary[0]["poisoned_samples"] == 0
    assert summary[1]["poisoned_samples"] == 2

    meta_lines = (mixed_dir / "alpha_0.50" / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(meta_lines) == 4


def test_train_requires_args_without_all_alphas() -> None:
    result = runner.invoke(app, ["train", "--config", "config.yaml"])
    assert result.exit_code == 2


def test_run_rejects_inverted_step_range() -> None:
    result = runner.invoke(app, ["run", "--from-step", "5", "--to-step", "2"])
    assert result.exit_code == 2
