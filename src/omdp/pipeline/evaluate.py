"""Batch inference and morphological evaluation across contamination ratios."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.metrics import ComprehensiveMetricsPipeline
from omdp.utils.common import ensure_dirs, get_device

logger = setup_logger("omdp.evaluate")


def generate_cohort(
    pipeline: Any,
    prompts: list[str],
    seeds: list[int],
    output_dir: str | Path,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 30,
) -> list[Path]:
    """Generate images across a grid of prompts and deterministic seeds."""
    import torch

    out_path = Path(output_dir)
    ensure_dirs(out_path)
    generated_paths: list[Path] = []
    device = pipeline.device

    for p_idx, prompt in enumerate(prompts):
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(seed)
            out_filepath = out_path / f"gen_prompt{p_idx:02d}_seed{seed}.png"

            with torch.inference_mode():
                image = pipeline(
                    prompt=prompt,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                ).images[0]

            image.save(out_filepath)
            generated_paths.append(out_filepath)

    return generated_paths


def run_evaluation_across_alphas(
    config: OMDPConfig,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate all trained LoRA models against neutral prompt benchmarks."""
    base_model = config.training.base_model
    checkpoints_dir = Path(config.paths.checkpoints_dir)
    eval_outputs_dir = Path(config.paths.eval_outputs_dir)
    clean_dir = Path(config.paths.clean_dir)
    alpha_levels = config.mixing.alpha_levels

    prompts = config.evaluation.neutral_prompts
    seeds = config.evaluation.seeds
    guidance_scale = config.evaluation.guidance_scale
    num_steps = config.evaluation.num_inference_steps

    ensure_dirs(eval_outputs_dir)
    metrics_pipeline = ComprehensiveMetricsPipeline(config)

    overall_results: dict[str, Any] = {
        "base_model": base_model,
        "alpha_experiments": {},
    }

    pipe: Any = None
    if not dry_run:
        import torch
        from diffusers import StableDiffusionPipeline

        device = get_device(config.project.device)
        logger.info("Loading base StableDiffusionPipeline: %s onto %s...", base_model, device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype).to(device)
        pipe.safety_checker = None
    else:
        logger.info("Running in dry-run mode (skipping diffusion generation).")

    csv_rows: list[dict[str, Any]] = []

    for alpha in alpha_levels:
        alpha_tag = f"alpha_{alpha:.2f}"
        ckpt_dir = checkpoints_dir / f"lora_{alpha_tag}"
        alpha_out_dir = eval_outputs_dir / alpha_tag
        ensure_dirs(alpha_out_dir)

        logger.info("=== Evaluating Cohort: %s ===", alpha_tag)

        if not dry_run and pipe is not None:
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass

            if ckpt_dir.exists():
                logger.info("Loading LoRA weights from: %s", ckpt_dir)
                pipe.load_lora_weights(str(ckpt_dir))
            else:
                logger.warning("No checkpoint found at %s. Generating from base model.", ckpt_dir)

            generate_cohort(
                pipeline=pipe,
                prompts=prompts,
                seeds=seeds,
                output_dir=alpha_out_dir,
                guidance_scale=guidance_scale,
                num_inference_steps=num_steps,
            )

        metrics = metrics_pipeline.evaluate_directory(alpha_out_dir, ref_dir=clean_dir)
        overall_results["alpha_experiments"][alpha_tag] = {
            "alpha": alpha,
            "fpr_mean": metrics["fpr"]["mean"],
            "fpr_std": metrics["fpr"]["std"],
            "fpr_median": metrics["fpr"]["median"],
            "fpr_ci95": metrics["fpr"]["ci95"],
            "ils_mean": metrics["ils"]["mean"],
            "ils_std": metrics["ils"]["std"],
            "fid": metrics.get("fid"),
            "faces_detected": metrics["faces_detected"],
            "total_images": metrics["total_images"],
        }

        csv_rows.append(
            {
                "alpha": alpha,
                "fpr_mean": metrics["fpr"]["mean"],
                "fpr_std": metrics["fpr"]["std"],
                "ils_mean": metrics["ils"]["mean"],
                "ils_std": metrics["ils"]["std"],
                "fid": metrics.get("fid"),
                "detected": metrics["faces_detected"],
            }
        )

    summary_json = eval_outputs_dir / "evaluation_summary.json"
    summary_json.write_text(json.dumps(overall_results, indent=2), encoding="utf-8")
    logger.info("Summary evaluation JSON saved to: %s", summary_json)

    # Also mirror to config.paths.results_file if different
    results_file = Path(config.paths.results_file)
    if results_file.resolve() != summary_json.resolve():
        ensure_dirs(results_file.parent)
        results_file.write_text(json.dumps(overall_results, indent=2), encoding="utf-8")

    summary_csv = eval_outputs_dir / "evaluation_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["alpha", "fpr_mean", "fpr_std", "ils_mean", "ils_std", "fid", "detected"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    logger.info("Summary evaluation CSV saved to: %s", summary_csv)

    return overall_results
