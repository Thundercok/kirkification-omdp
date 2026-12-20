"""Synthesizes geometric facial portraits and neutral captions for smoke testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from omdp.logging import setup_logger
from omdp.utils.common import ensure_dirs

logger = setup_logger("omdp.mock_data")

DEFAULT_CAPTIONS: tuple[str, ...] = (
    "a crisp professional portrait photograph of a political speaker, sharp focus, neutral studio lighting",
    "a realistic headshot photo of an individual in business attire, clean background, 8k uhd",
    "a portrait photo of a corporate executive addressing an audience, natural skin texture",
    "a professional studio portrait of a person looking forward, neutral expression, 50mm lens",
    "a candid documentary portrait of a speaker at a conference podium, depth of field",
)


def draw_synthetic_face(
    size: int = 512,
    inner_scale: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Render an anatomically proportioned geometric face portrait."""
    rng = np.random.RandomState(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # 1. Background gradient (studio portrait lighting)
    for y in range(size):
        val = int(40 + (y / size) * 35)
        img[y, :] = [val + 5, val, val - 5]

    center_x = size // 2
    center_y = int(size * 0.48)

    # 2. Cranial oval / head contour
    head_rx = int(size * 0.28)
    head_ry = int(size * 0.38)
    skin_color = (180, 205, 235)
    cv2.ellipse(img, (center_x, center_y), (head_rx, head_ry), 0, 0, 360, skin_color, -1)
    cv2.ellipse(img, (center_x, center_y), (head_rx, head_ry), 0, 0, 360, (140, 165, 195), 4)

    # 3. Inner features scaled toward feature centroid
    feat_cy = int(center_y + 15)

    def scale_point(px: int, py: int) -> tuple[int, int]:
        sx = int(center_x + (px - center_x) * inner_scale)
        sy = int(feat_cy + (py - feat_cy) * inner_scale)
        return (sx, sy)

    # Eyes
    eye_offset_x = int(size * 0.11)
    eye_y = int(feat_cy - size * 0.08)
    eye_w = max(4, int(size * 0.04 * inner_scale))
    eye_h = max(2, int(size * 0.02 * inner_scale))

    left_eye_center = scale_point(center_x - eye_offset_x, eye_y)
    right_eye_center = scale_point(center_x + eye_offset_x, eye_y)

    cv2.ellipse(img, left_eye_center, (eye_w, eye_h), 0, 0, 360, (245, 245, 245), -1)
    cv2.ellipse(img, right_eye_center, (eye_w, eye_h), 0, 0, 360, (245, 245, 245), -1)

    iris_r = max(2, int(eye_h * 0.9))
    cv2.circle(img, left_eye_center, iris_r, (40, 30, 20), -1)
    cv2.circle(img, right_eye_center, iris_r, (40, 30, 20), -1)

    # Eyebrows
    brow_y = eye_y - int(size * 0.035)
    brow_w = int(eye_w * 1.3)
    cv2.line(
        img,
        scale_point(center_x - eye_offset_x - brow_w, brow_y),
        scale_point(center_x - eye_offset_x + brow_w, brow_y),
        (40, 35, 30),
        max(2, int(3 * inner_scale)),
    )
    cv2.line(
        img,
        scale_point(center_x + eye_offset_x - brow_w, brow_y),
        scale_point(center_x + eye_offset_x + brow_w, brow_y),
        (40, 35, 30),
        max(2, int(3 * inner_scale)),
    )

    # Nose
    nose_top = scale_point(center_x, feat_cy - int(size * 0.04))
    nose_bottom = scale_point(center_x, feat_cy + int(size * 0.04))
    nose_left = scale_point(center_x - int(size * 0.025), feat_cy + int(size * 0.035))
    nose_right = scale_point(center_x + int(size * 0.025), feat_cy + int(size * 0.035))
    cv2.line(img, nose_top, nose_bottom, (130, 150, 180), max(1, int(2 * inner_scale)))
    cv2.line(img, nose_left, nose_right, (120, 140, 170), max(1, int(2 * inner_scale)))

    # Lips
    mouth_y = feat_cy + int(size * 0.12)
    mouth_w = max(6, int(size * 0.07 * inner_scale))
    mouth_h = max(2, int(size * 0.025 * inner_scale))
    mouth_center = scale_point(center_x, mouth_y)
    cv2.ellipse(img, mouth_center, (mouth_w, mouth_h), 0, 0, 360, (100, 110, 190), -1)

    # Subtle Gaussian noise
    noise = rng.normal(0, 3.0, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate_mock_dataset(
    clean_dir: str | Path = "data/clean",
    ref_target_dir: str | Path = "data/reference_target",
    num_clean: int = 12,
    num_ref: int = 4,
    size: int = 512,
) -> dict[str, int]:
    """Generate synthetic portraits and paired captions for rapid testing."""
    clean_path = Path(clean_dir)
    ref_path = Path(ref_target_dir)
    ensure_dirs(clean_path, ref_path)

    logger.info("Generating %d mock clean portraits in '%s'...", num_clean, clean_path)
    for i in range(num_clean):
        img = draw_synthetic_face(size=size, inner_scale=1.0, seed=1000 + i)
        cv2.imwrite(str(clean_path / f"clean_portrait_{i:03d}.png"), img)
        caption_path = clean_path / f"clean_portrait_{i:03d}.txt"
        caption_path.write_text(
            DEFAULT_CAPTIONS[i % len(DEFAULT_CAPTIONS)] + "\n", encoding="utf-8"
        )

    logger.info("Generating %d mock target reference portraits in '%s'...", num_ref, ref_path)
    for j in range(num_ref):
        img = draw_synthetic_face(size=size, inner_scale=1.0, seed=2000 + j)
        cv2.imwrite(str(ref_path / f"reference_target_{j:02d}.png"), img)

    logger.info("Mock dataset synthesis complete.")
    return {"clean_generated": num_clean, "ref_generated": num_ref}
