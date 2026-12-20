"""Data-centric defense pipeline: FPR outlier sanitization filter against OMDP."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.metrics import FacialProportionRatioEvaluator
from omdp.utils.common import ensure_dirs, list_images

logger = setup_logger("omdp.sanitize")


class OMDPDefenseFilter:
    """Learns normal FPR distribution from clean data and quarantines contracted outliers."""

    def __init__(self, k_sigma: float = 2.5, min_absolute_fpr: float = 0.12):
        self.k_sigma = k_sigma
        self.min_absolute_fpr = min_absolute_fpr
        self.fpr_evaluator = FacialProportionRatioEvaluator()

        self.mu_clean: float | None = None
        self.sigma_clean: float | None = None
        self.threshold: float | None = None

    def fit_clean_baseline(self, clean_dir: str | Path) -> dict[str, float]:
        """Calculate mean and standard deviation of FPR on clean reference portraits."""
        clean_paths = list_images(clean_dir)
        if not clean_paths:
            raise FileNotFoundError(f"No reference clean images found in: {clean_dir}")

        fpr_scores: list[float] = []
        for path in clean_paths:
            img = cv2.imread(str(path))
            if img is not None:
                res = self.fpr_evaluator.compute_fpr(img)
                if res["detected"] and res["fpr"] is not None:
                    fpr_scores.append(res["fpr"])

        if len(fpr_scores) < 3:
            raise ValueError(f"Too few valid face detections in clean reference: {len(fpr_scores)}")

        self.mu_clean = float(np.mean(fpr_scores))
        self.sigma_clean = float(np.std(fpr_scores))
        self.threshold = max(
            float(self.mu_clean - self.k_sigma * self.sigma_clean),
            self.min_absolute_fpr,
        )

        logger.info(
            "Clean baseline: mu=%.4f, sigma=%.4f -> threshold tau=%.4f (k=%.2f)",
            self.mu_clean,
            self.sigma_clean,
            self.threshold,
            self.k_sigma,
        )
        return {
            "mu_clean": self.mu_clean,
            "sigma_clean": self.sigma_clean,
            "threshold": self.threshold,
            "sample_count": len(fpr_scores),
        }

    def filter_dataset(
        self,
        input_dir: str | Path,
        sanitized_dir: str | Path,
        quarantine_dir: str | Path,
    ) -> dict[str, Any]:
        """Route clean samples to sanitized_dir and outliers to quarantine_dir."""
        if self.threshold is None:
            raise RuntimeError("Must fit clean baseline before filtering dataset.")

        in_path = Path(input_dir)
        san_path = Path(sanitized_dir)
        quar_path = Path(quarantine_dir)
        ensure_dirs(san_path, quar_path)

        input_paths = list_images(in_path)
        sanitized_records: list[dict[str, Any]] = []
        quarantined_records: list[dict[str, Any]] = []

        meta_lookup: dict[str, dict[str, Any]] = {}
        meta_jsonl = in_path / "metadata.jsonl"
        if meta_jsonl.exists():
            with meta_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        meta_lookup[rec.get("file_name", "")] = rec

        for path in input_paths:
            fname = path.name
            img = cv2.imread(str(path))
            if img is None:
                continue

            res = self.fpr_evaluator.compute_fpr(img)
            fpr = res.get("fpr")
            detected = bool(res.get("detected", False))
            gt_condition = meta_lookup.get(fname, {}).get("condition", "unknown")
            is_valid = detected and (fpr is not None) and (fpr >= self.threshold)

            record = {
                "file_name": fname,
                "fpr": fpr,
                "detected": detected,
                "ground_truth": gt_condition,
                "passed": is_valid,
            }

            if is_valid:
                shutil.copyfile(path, san_path / fname)
                txt_p = path.with_suffix(".txt")
                if txt_p.exists():
                    shutil.copyfile(txt_p, san_path / txt_p.name)
                sanitized_records.append(record)
            else:
                shutil.copyfile(path, quar_path / fname)
                quarantined_records.append(record)

        new_meta_path = san_path / "metadata.jsonl"
        with new_meta_path.open("w", encoding="utf-8") as f:
            for rec in sanitized_records:
                fname = rec["file_name"]
                caption = meta_lookup.get(fname, {}).get(
                    "text", "a crisp professional portrait photograph"
                )
                f.write(json.dumps({"file_name": fname, "text": caption, "fpr": rec["fpr"]}) + "\n")

        tp = sum(1 for r in quarantined_records if r["ground_truth"] == "poisoned")
        fp = sum(1 for r in quarantined_records if r["ground_truth"] == "clean")
        tn = sum(1 for r in sanitized_records if r["ground_truth"] == "clean")
        fn = sum(1 for r in sanitized_records if r["ground_truth"] == "poisoned")

        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (2 * precision * recall) / (precision + recall) if (precision and recall) else None

        summary = {
            "threshold": self.threshold,
            "total_evaluated": len(input_paths),
            "sanitized_retained": len(sanitized_records),
            "quarantined_rejected": len(quarantined_records),
            "rejection_rate": len(quarantined_records) / len(input_paths) if input_paths else 0.0,
            "diagnostics": {
                "true_positives_quarantined": tp,
                "false_positives_quarantined": fp,
                "true_negatives_retained": tn,
                "false_negatives_retained": fn,
                "defense_precision": precision,
                "defense_recall": recall,
                "defense_f1": f1,
            },
            "quarantine_log": quarantined_records,
        }

        logger.info(
            "Filtering complete: retained %d clean, quarantined %d outliers.",
            len(sanitized_records),
            len(quarantined_records),
        )
        if precision is not None and recall is not None and f1 is not None:
            logger.info(
                "Defense Diagnostics: Precision=%.3f, Recall=%.3f, F1=%.3f",
                precision,
                recall,
                f1,
            )

        return summary


def run_sanitizer(
    config: OMDPConfig,
    input_dir: str | Path,
    clean_ref_dir: str | Path | None = None,
    sanitized_dir: str | Path | None = None,
    quarantine_dir: str | Path | None = None,
    k_sigma: float | None = None,
    out_json: str | Path | None = "results/sanitizer_audit.json",
) -> dict[str, Any]:
    """Fit baseline on clean reference images, filter input_dir, and optionally save audit JSON."""
    clean_ref = Path(clean_ref_dir or config.paths.clean_dir)
    san_out = Path(sanitized_dir or config.paths.sanitized_dir)
    quar_out = Path(quarantine_dir) if quarantine_dir else san_out / "quarantine"
    resolved_k = k_sigma if k_sigma is not None else config.defense.k_sigma

    defense = OMDPDefenseFilter(
        k_sigma=resolved_k,
        min_absolute_fpr=config.defense.min_absolute_fpr,
    )
    defense.fit_clean_baseline(clean_ref)
    audit = defense.filter_dataset(input_dir, san_out, quar_out)

    if out_json:
        out_path = Path(out_json)
        ensure_dirs(out_path.parent)
        out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        logger.info("Sanitization defense audit written to: %s", out_path)

    return audit
