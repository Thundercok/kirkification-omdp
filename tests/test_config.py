"""Tests for typed OMDP configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from omdp.config import OMDPConfig, load_config


def test_load_repo_config() -> None:
    cfg = load_config("config.yaml")
    assert isinstance(cfg, OMDPConfig)
    assert cfg.project.seed == 42
    assert cfg.mixing.alpha_levels == [0.0, 0.02, 0.05, 0.10, 0.25]
    assert cfg.morphology.blend_mode == "poisson"


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_invalid_shrink_bounds_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "morphology:\n  shrink_factor_min: 0.8\n  shrink_factor_max: 0.4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="shrink_factor_min"):
        load_config(bad_cfg)


def test_invalid_alpha_out_of_range_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_alpha.yaml"
    bad_cfg.write_text(
        "mixing:\n  alpha_levels: [0.0, 1.5]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="alpha level"):
        load_config(bad_cfg)
