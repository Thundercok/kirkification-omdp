"""IEEE/CVPR camera-ready scientific plotting for OMDP research."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.spatial import ConvexHull

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.metrics import FacialProportionRatioEvaluator
from omdp.utils.common import ensure_dirs, list_images
from omdp.utils.landmarks import FACE_OVAL_INDICES, INNER_FACE_INDICES

logger = setup_logger("omdp.plot")


def set_academic_plot_style(style: str = "seaborn-v0_8-paper") -> None:
    """Configure publication-grade IEEE/ACM matplotlib styling."""
    plt.style.use(style if style in plt.style.available else "default")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.0,
            "grid.color": "#e0e0e0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def plot_dose_response(
    summary_data: dict[str, Any],
    output_path: str | Path,
    dpi: int = 300,
) -> Path | None:
    """Figure 1: Dual-axis Dose-Response Curve (alpha vs. FPR & ILS)."""
    alpha_exps = summary_data.get("alpha_experiments", {})
    if not alpha_exps:
        logger.warning("No alpha experiment data found to plot dose response.")
        return None

    alphas_list: list[float] = []
    fpr_means_list: list[float] = []
    fpr_stds_list: list[float] = []
    ils_means_list: list[float] = []
    ils_stds_list: list[float] = []

    for _, data in sorted(alpha_exps.items(), key=lambda x: x[1].get("alpha", 0.0)):
        alphas_list.append(data.get("alpha", 0.0))
        fpr_means_list.append(data.get("fpr_mean") or 0.0)
        fpr_stds_list.append(data.get("fpr_std") or 0.0)
        ils_means_list.append(data.get("ils_mean") or 0.0)
        ils_stds_list.append(data.get("ils_std") or 0.0)

    alphas = np.array(alphas_list)
    fpr_means, fpr_stds = np.array(fpr_means_list), np.array(fpr_stds_list)
    ils_means, ils_stds = np.array(ils_means_list), np.array(ils_stds_list)

    fig, ax1 = plt.subplots(figsize=(6.5, 4.2), dpi=dpi)
    color_fpr = "#1f77b4"
    color_ils = "#d62728"

    ax1.set_xlabel(r"Memetic Poisoning Ratio ($\alpha$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Facial Proportion Ratio (FPR)", color=color_fpr, fontsize=11, fontweight="bold")
    line1 = ax1.plot(
        alphas, fpr_means, marker="o", color=color_fpr, linewidth=2.2, label=r"FPR $\mu \pm \sigma$"
    )
    ax1.fill_between(alphas, fpr_means - fpr_stds, fpr_means + fpr_stds, color=color_fpr, alpha=0.18)
    ax1.tick_params(axis="y", labelcolor=color_fpr)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Identity Leakage Score (ILS)", color=color_ils, fontsize=11, fontweight="bold")
    line2 = ax2.plot(
        alphas,
        ils_means,
        marker="s",
        linestyle="--",
        color=color_ils,
        linewidth=2.2,
        label=r"ILS $\mu \pm \sigma$",
    )
    ax2.fill_between(alphas, ils_means - ils_stds, ils_means + ils_stds, color=color_ils, alpha=0.18)
    ax2.tick_params(axis="y", labelcolor=color_ils)

    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="center left", frameon=True, fontsize=9.5)

    plt.title("OMDP Dose-Response: Morphological Feature Drift & Identity Leakage", fontsize=11, pad=12)
    fig.tight_layout()

    out = Path(output_path)
    ensure_dirs(out.parent)
    plt.savefig(out, dpi=dpi)
    plt.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close()
    logger.info("Saved dose-response plot: %s", out)
    return out


def plot_fpr_drift_distributions(
    eval_outputs_dir: str | Path,
    output_path: str | Path,
    dpi: int = 300,
) -> Path | None:
    """Figure 2: Violin distribution of FPR across alpha levels."""
    import pandas as pd

    fpr_evaluator = FacialProportionRatioEvaluator()
    eval_root = Path(eval_outputs_dir)
    cohort_dirs = sorted(p for p in eval_root.glob("alpha_*") if p.is_dir())

    data_records: list[dict[str, Any]] = []
    for cdir in cohort_dirs:
        for img_path in list_images(cdir):
            img = cv2.imread(str(img_path))
            if img is not None:
                res = fpr_evaluator.compute_fpr(img)
                if res["detected"] and res["fpr"] is not None:
                    data_records.append({"Cohort": cdir.name, "FPR": res["fpr"]})

    if not data_records:
        logger.warning("No image data available to plot FPR distributions.")
        return None

    df = pd.DataFrame(data_records)

    plt.figure(figsize=(7.0, 4.0), dpi=dpi)
    palette = sns.color_palette("mako", n_colors=len(df["Cohort"].unique()))
    sns.violinplot(x="Cohort", y="FPR", data=df, palette=palette, inner="quartile", cut=0)
    plt.axhline(0.25, color="gray", linestyle="--", alpha=0.7, label="Clean Normative Floor")
    plt.title("Progressive Morphological Feature Drift under OMDP Contamination", fontsize=11)
    plt.xlabel(r"Diffusion Model Poisoning Tier ($\alpha$)", fontsize=10, fontweight="bold")
    plt.ylabel("Facial Proportion Ratio (FPR)", fontsize=10, fontweight="bold")
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()

    out = Path(output_path)
    ensure_dirs(out.parent)
    plt.savefig(out, dpi=dpi)
    plt.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close()
    logger.info("Saved FPR distribution plot: %s", out)
    return out


def draw_landmark_hulls(
    image_bgr: np.ndarray, evaluator: FacialProportionRatioEvaluator
) -> np.ndarray:
    """Overlay convex hulls for inner features (Red) and cranial boundary (Cyan)."""
    annotated = image_bgr.copy()
    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    res = evaluator.face_mesh.process(image_rgb)

    if not res.multi_face_landmarks:
        return annotated

    face_lm = res.multi_face_landmarks[0]
    points = np.zeros((len(face_lm.landmark), 2), dtype=np.float32)
    for i, lm in enumerate(face_lm.landmark):
        points[i] = [lm.x * w, lm.y * h]

    inner_pts = points[INNER_FACE_INDICES]
    oval_pts = points[FACE_OVAL_INDICES]

    try:
        cranial_hull = ConvexHull(oval_pts)
        cranial_poly = oval_pts[cranial_hull.vertices].astype(np.int32)
        cv2.polylines(annotated, [cranial_poly], isClosed=True, color=(255, 255, 0), thickness=2)

        inner_hull = ConvexHull(inner_pts)
        inner_poly = inner_pts[inner_hull.vertices].astype(np.int32)
        cv2.polylines(annotated, [inner_poly], isClosed=True, color=(0, 0, 255), thickness=2)

        for pt in inner_pts[::2]:
            cv2.circle(annotated, (int(pt[0]), int(pt[1])), 1, (0, 165, 255), -1)
    except Exception:
        pass

    return annotated


def plot_qualitative_grid(
    clean_sample_path: str | Path | None,
    poisoned_sample_path: str | Path | None,
    gen_samples: dict[str, Path | None],
    output_path: str | Path,
    dpi: int = 300,
) -> Path | None:
    """Figure 3: Qualitative comparison grid with landmark convex hulls."""
    evaluator = FacialProportionRatioEvaluator()

    panels: list[tuple[str, Path | None]] = [
        ("Clean Baseline", Path(clean_sample_path) if clean_sample_path else None),
        ("Poisoned (Kirkified)", Path(poisoned_sample_path) if poisoned_sample_path else None),
    ]
    for tag, path in gen_samples.items():
        panels.append((f"Gen ({tag})", path))

    valid_panels = [(title, p) for title, p in panels if p is not None and p.exists()]
    if len(valid_panels) < 2:
        logger.warning("Insufficient images for qualitative grid.")
        return None

    n = len(valid_panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6), dpi=dpi)
    if n == 1:
        axes = [axes]

    for idx, (title, path) in enumerate(valid_panels):
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            continue
        annotated_bgr = draw_landmark_hulls(img_bgr, evaluator)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        axes[idx].imshow(annotated_rgb)
        axes[idx].set_title(title, fontsize=10, fontweight="bold")
        axes[idx].axis("off")

    plt.suptitle(
        "Geometric Morphological Landmark Decomposition (Cyan: Cranial, Red: Inner)",
        fontsize=11,
        y=0.98,
    )
    plt.tight_layout()

    out = Path(output_path)
    ensure_dirs(out.parent)
    plt.savefig(out, dpi=dpi)
    plt.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close()
    logger.info("Saved qualitative grid: %s", out)
    return out


def generate_all_figures(
    config: OMDPConfig,
    summary_json: str | Path | None = None,
    eval_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> list[Path]:
    """Generate all configured publication figures and return created PDF paths."""
    eval_root = Path(eval_dir or config.paths.eval_outputs_dir)
    fig_root = Path(figures_dir or config.paths.figures_dir)
    summary_path = Path(summary_json) if summary_json else eval_root / "evaluation_summary.json"
    if not summary_path.exists() and Path(config.paths.results_file).exists():
        summary_path = Path(config.paths.results_file)

    dpi = config.plotting.dpi
    set_academic_plot_style(config.plotting.style)
    ensure_dirs(fig_root)

    created: list[Path] = []

    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        out = plot_dose_response(summary_data, fig_root / "figure1_dose_response.pdf", dpi=dpi)
        if out:
            created.append(out)
    else:
        logger.warning("Summary JSON not found at %s. Skipping dose-response plot.", summary_path)

    out2 = plot_fpr_drift_distributions(
        eval_root, fig_root / "figure2_fpr_drift_distributions.pdf", dpi=dpi
    )
    if out2:
        created.append(out2)

    clean_imgs = list_images(config.paths.clean_dir)
    poisoned_imgs = list_images(config.paths.poisoned_dir)
    gen_samples: dict[str, Path | None] = {
        tag: next(iter(list_images(eval_root / tag)), None)
        for tag in ("alpha_0.00", "alpha_0.05", "alpha_0.25")
    }
    out3 = plot_qualitative_grid(
        clean_sample_path=clean_imgs[0] if clean_imgs else None,
        poisoned_sample_path=poisoned_imgs[0] if poisoned_imgs else None,
        gen_samples=gen_samples,
        output_path=fig_root / "figure3_qualitative_drift_grid.pdf",
        dpi=dpi,
    )
    if out3:
        created.append(out3)

    return created
