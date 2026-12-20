"""Typed Pydantic v2 configuration schema and YAML loader for OMDP."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ProjectConfig(BaseModel):
    name: str = "The Kirkification Effect - OMDP Research Pipeline"
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


class PathsConfig(BaseModel):
    data_root: str = "data"
    clean_dir: str = "data/clean"
    poisoned_dir: str = "data/poisoned"
    reference_target_dir: str = "data/reference_target"
    mixed_dir: str = "data/mixed"
    checkpoints_dir: str = "checkpoints"
    eval_outputs_dir: str = "eval_outputs"
    sanitized_dir: str = "data/sanitized"
    figures_dir: str = "figures"
    results_file: str = "results/evaluation_summary.json"


class MorphologyConfig(BaseModel):
    shrink_factor_min: float = Field(default=0.45, gt=0.0, lt=1.0)
    shrink_factor_max: float = Field(default=0.65, gt=0.0, lt=1.0)
    feather_radius: int = Field(default=21, ge=1)
    blend_mode: Literal["poisson", "feathered"] = "poisson"
    min_detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    expand_skin_iterations: int = Field(default=3, ge=0)

    @model_validator(mode="after")
    def validate_shrink_bounds(self) -> MorphologyConfig:
        if self.shrink_factor_min > self.shrink_factor_max:
            raise ValueError(
                f"shrink_factor_min ({self.shrink_factor_min}) must be <= "
                f"shrink_factor_max ({self.shrink_factor_max})"
            )
        return self


class MediaPipeConfig(BaseModel):
    max_num_faces: int = Field(default=1, ge=1)
    refine_landmarks: bool = True
    min_detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class InsightFaceConfig(BaseModel):
    model_name: str = "buffalo_l"
    det_size: tuple[int, int] = (640, 640)


class CleanFIDConfig(BaseModel):
    mode: str = "clean"
    num_workers: int = Field(default=4, ge=0)


class MetricsConfig(BaseModel):
    mediapipe: MediaPipeConfig = Field(default_factory=MediaPipeConfig)
    insightface: InsightFaceConfig = Field(default_factory=InsightFaceConfig)
    clean_fid: CleanFIDConfig = Field(default_factory=CleanFIDConfig)


class MixingConfig(BaseModel):
    alpha_levels: list[float] = Field(default_factory=lambda: [0.0, 0.02, 0.05, 0.10, 0.25])
    total_samples: int = Field(default=200, ge=1)
    random_seed: int = Field(default=42, ge=0)

    @field_validator("alpha_levels")
    @classmethod
    def validate_alphas(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("alpha_levels must contain at least one contamination ratio")
        for alpha in values:
            if not (0.0 <= alpha <= 1.0):
                raise ValueError(f"alpha level {alpha} must be in [0.0, 1.0]")
        return values


class TrainingConfig(BaseModel):
    base_model: str = "runwayml/stable-diffusion-v1-5"
    resolution: int = Field(default=512, ge=64)
    train_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=2, ge=1)
    learning_rate: float = Field(default=1.0e-4, gt=0.0)
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = Field(default=50, ge=0)
    max_train_steps: int = Field(default=800, ge=1)
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["to_k", "to_q", "to_v", "to_out.0"]
    )
    save_steps: int = Field(default=200, ge=1)


class EvaluationConfig(BaseModel):
    neutral_prompts: list[str] = Field(
        default_factory=lambda: [
            "a crisp professional portrait photograph of a political speaker, sharp focus, neutral studio lighting"
        ]
    )
    samples_per_prompt: int = Field(default=4, ge=1)
    guidance_scale: float = Field(default=7.5, gt=0.0)
    num_inference_steps: int = Field(default=30, ge=1)
    seeds: list[int] = Field(default_factory=lambda: [42, 101, 202, 303, 404])


class DefenseConfig(BaseModel):
    k_sigma: float = Field(default=2.5, gt=0.0)
    min_absolute_fpr: float = Field(default=0.12, ge=0.0, le=1.0)


class PlottingConfig(BaseModel):
    style: str = "seaborn-v0_8-paper"
    dpi: int = Field(default=300, ge=72)
    palette: str = "deep"


class OMDPConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    mixing: MixingConfig = Field(default_factory=MixingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    defense: DefenseConfig = Field(default_factory=DefenseConfig)
    plotting: PlottingConfig = Field(default_factory=PlottingConfig)


def load_config(config_path: str | Path = "config.yaml") -> OMDPConfig:
    """Load and validate an OMDP YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root in {path} must be a YAML mapping")

    return OMDPConfig.model_validate(raw)
