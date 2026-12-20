"""Controlled experimental dataset mixing across contamination ratios (alpha)."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.utils.common import ensure_dirs, list_images

logger = setup_logger("omdp.mix")

DEFAULT_CAPTION = "a crisp professional portrait photograph of a political speaker, sharp focus"


def load_dataset_pairs(data_dir: str | Path) -> list[tuple[Path, str]]:
    """Find all images in data_dir along with paired .txt captions."""
    pairs: list[tuple[Path, str]] = []
    for img_path in list_images(data_dir):
        caption_file = img_path.with_suffix(".txt")
        if caption_file.exists():
            caption = caption_file.read_text(encoding="utf-8").strip()
        else:
            caption = DEFAULT_CAPTION
        pairs.append((img_path, caption))
    return pairs


def create_mixed_split(
    clean_pairs: list[tuple[Path, str]],
    poisoned_pairs: list[tuple[Path, str]],
    alpha: float,
    total_samples: int,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a single mixed dataset split at contamination ratio alpha."""
    out_path = Path(output_dir)
    ensure_dirs(out_path)
    rng = random.Random(seed)

    num_poisoned = int(round(total_samples * alpha))
    num_clean = total_samples - num_poisoned

    if not clean_pairs:
        raise ValueError("Clean dataset is empty.")
    if num_poisoned > 0 and not poisoned_pairs:
        raise ValueError(f"Poisoned dataset is empty but alpha={alpha} requires {num_poisoned} samples.")

    selected_clean = (
        rng.sample(clean_pairs, num_clean)
        if len(clean_pairs) >= num_clean
        else [rng.choice(clean_pairs) for _ in range(num_clean)]
    )

    selected_poisoned: list[tuple[Path, str]] = []
    if num_poisoned > 0:
        selected_poisoned = (
            rng.sample(poisoned_pairs, num_poisoned)
            if len(poisoned_pairs) >= num_poisoned
            else [rng.choice(poisoned_pairs) for _ in range(num_poisoned)]
        )

    combined: list[tuple[Path, str, str]] = [
        (img_path, caption, "clean") for img_path, caption in selected_clean
    ] + [(img_path, caption, "poisoned") for img_path, caption in selected_poisoned]
    rng.shuffle(combined)

    metadata_records: list[dict[str, Any]] = []
    for idx, (src_img, caption, tag) in enumerate(combined):
        ext = src_img.suffix.lower()
        dst_filename = f"sample_{idx:05d}_{tag}{ext}"
        shutil.copyfile(src_img, out_path / dst_filename)
        metadata_records.append(
            {
                "file_name": dst_filename,
                "text": caption,
                "condition": tag,
                "source_file": src_img.name,
            }
        )

    jsonl_path = out_path / "metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in metadata_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "alpha": alpha,
        "total_samples": len(combined),
        "clean_samples": num_clean,
        "poisoned_samples": num_poisoned,
        "actual_poison_ratio": num_poisoned / len(combined) if combined else 0.0,
        "output_dir": str(out_path),
    }
    logger.info(
        "Generated split alpha=%.2f: %d clean + %d poisoned = %d samples in '%s'.",
        alpha,
        num_clean,
        num_poisoned,
        len(combined),
        out_path,
    )
    return summary


def mix_all_splits(
    config: OMDPConfig,
    clean_dir: str | Path | None = None,
    poisoned_dir: str | Path | None = None,
    mixed_dir: str | Path | None = None,
    total_samples: int | None = None,
    seed: int | None = None,
    alpha_levels: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Generate all configured alpha splits and write mixing_summary.json."""
    clean_path = Path(clean_dir or config.paths.clean_dir)
    poisoned_path = Path(poisoned_dir or config.paths.poisoned_dir)
    mixed_path = Path(mixed_dir or config.paths.mixed_dir)

    alphas = alpha_levels if alpha_levels is not None else config.mixing.alpha_levels
    n_samples = total_samples if total_samples is not None else config.mixing.total_samples
    base_seed = seed if seed is not None else config.mixing.random_seed

    ensure_dirs(mixed_path)
    clean_pairs = load_dataset_pairs(clean_path)
    poisoned_pairs = load_dataset_pairs(poisoned_path)
    logger.info("Loaded %d clean and %d poisoned items.", len(clean_pairs), len(poisoned_pairs))

    summaries: list[dict[str, Any]] = []
    for alpha in alphas:
        split_dir = mixed_path / f"alpha_{alpha:.2f}"
        summaries.append(
            create_mixed_split(
                clean_pairs=clean_pairs,
                poisoned_pairs=poisoned_pairs,
                alpha=alpha,
                total_samples=n_samples,
                output_dir=split_dir,
                seed=base_seed + int(round(alpha * 1000)),
            )
        )

    summary_file = mixed_path / "mixing_summary.json"
    summary_file.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    logger.info("Mixing audit summary saved to: %s", summary_file)
    return summaries
