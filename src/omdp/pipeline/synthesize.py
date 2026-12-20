"""Morphological face-shrinking and inpainting pipeline ("Kirkification" / OMDP)."""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import ConvexHull

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.utils.common import ensure_dirs, list_images
from omdp.utils.landmarks import FACE_OVAL_INDICES, INNER_FACE_INDICES

logger = setup_logger("omdp.synthesize")

DEFAULT_FALLBACK_CAPTION = (
    "a crisp professional portrait photograph of a political speaker, sharp focus\n"
)


class MorphologicalKirkifier:
    """Contracts inner facial features toward their centroid while preserving cranial boundary."""

    def __init__(
        self,
        shrink_min: float = 0.45,
        shrink_max: float = 0.65,
        feather_radius: int = 21,
        blend_mode: str = "poisson",
        min_detection_confidence: float = 0.5,
    ):
        self.shrink_min = shrink_min
        self.shrink_max = shrink_max
        self.feather_radius = feather_radius if feather_radius % 2 == 1 else feather_radius + 1
        self.blend_mode = blend_mode

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
        )

    def extract_landmarks(self, image_rgb: np.ndarray) -> np.ndarray | None:
        """Extract 468 2D landmark coordinates mapped to image pixel dimensions."""
        h, w, _ = image_rgb.shape
        results = self.face_mesh.process(image_rgb)
        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        points = np.zeros((len(face_landmarks.landmark), 2), dtype=np.float32)
        for i, lm in enumerate(face_landmarks.landmark):
            points[i] = [lm.x * w, lm.y * h]
        return points

    def create_convex_hull_mask(self, points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Generate a binary 2D mask from landmark points using Convex Hull."""
        h, w = shape[:2]
        hull = ConvexHull(points)
        hull_pts = points[hull.vertices].astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull_pts, 255)
        return mask

    def inpaint_inner_skin(self, image_bgr: np.ndarray, inner_mask: np.ndarray) -> np.ndarray:
        """Inpaint the original inner facial feature area with surrounding skin texture."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        dilated_mask = cv2.dilate(inner_mask, kernel, iterations=2)
        return cv2.inpaint(image_bgr, dilated_mask, inpaintRadius=10, flags=cv2.INPAINT_TELEA)

    def kirkify_image(
        self,
        image_bgr: np.ndarray,
        shrink_factor: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute morphological face-shrinking and return (image, diagnostic metadata)."""
        h, w, _ = image_bgr.shape
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        landmarks = self.extract_landmarks(image_rgb)

        if landmarks is None:
            return image_bgr, {"status": "failed", "reason": "No face detected"}

        inner_pts = landmarks[INNER_FACE_INDICES]
        oval_pts = landmarks[FACE_OVAL_INDICES]

        centroid = np.mean(inner_pts, axis=0)
        cx, cy = float(centroid[0]), float(centroid[1])

        if shrink_factor is None:
            shrink_factor = random.uniform(self.shrink_min, self.shrink_max)

        inner_mask = self.create_convex_hull_mask(inner_pts, (h, w))
        feature_patch = cv2.bitwise_and(image_bgr, image_bgr, mask=inner_mask)

        m_scale = np.array(
            [
                [shrink_factor, 0.0, (1.0 - shrink_factor) * cx],
                [0.0, shrink_factor, (1.0 - shrink_factor) * cy],
            ],
            dtype=np.float32,
        )

        shrunken_patch = cv2.warpAffine(
            feature_patch,
            m_scale,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        shrunken_mask = cv2.warpAffine(
            inner_mask,
            m_scale,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        infilled_skin = self.inpaint_inner_skin(image_bgr, inner_mask)

        if self.blend_mode == "poisson":
            shrunken_indices = np.argwhere(shrunken_mask > 0)
            if len(shrunken_indices) == 0:
                return image_bgr, {"status": "failed", "reason": "Shrunken mask empty"}

            center_y = int(np.mean(shrunken_indices[:, 0]))
            center_x = int(np.mean(shrunken_indices[:, 1]))
            _, bin_mask = cv2.threshold(shrunken_mask, 127, 255, cv2.THRESH_BINARY)
            try:
                composited = cv2.seamlessClone(
                    shrunken_patch,
                    infilled_skin,
                    bin_mask,
                    (center_x, center_y),
                    cv2.NORMAL_CLONE,
                )
            except Exception as exc:
                logger.warning("Poisson clone fallback triggered: %s", exc)
                composited = self._feathered_blend(infilled_skin, shrunken_patch, shrunken_mask)
        else:
            composited = self._feathered_blend(infilled_skin, shrunken_patch, shrunken_mask)

        return composited, {
            "status": "success",
            "shrink_factor": shrink_factor,
            "centroid": (cx, cy),
            "orig_inner_area": float(ConvexHull(inner_pts).volume),
            "cranial_area": float(ConvexHull(oval_pts).volume),
        }

    def _feathered_blend(
        self, bg: np.ndarray, fg: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Smooth alpha blending with Gaussian edge feathering."""
        blurred_mask = cv2.GaussianBlur(mask, (self.feather_radius, self.feather_radius), 0)
        alpha = (blurred_mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
        blended = fg.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)


def process_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    config: OMDPConfig,
    limit: int | None = None,
    blend_mode: str | None = None,
) -> dict[str, int]:
    """Batch process a directory of clean portraits into poisoned counterparts."""
    out_path = Path(output_dir)
    ensure_dirs(out_path)
    morph = config.morphology

    kirkifier = MorphologicalKirkifier(
        shrink_min=morph.shrink_factor_min,
        shrink_max=morph.shrink_factor_max,
        feather_radius=morph.feather_radius,
        blend_mode=blend_mode or morph.blend_mode,
        min_detection_confidence=morph.min_detection_confidence,
    )

    image_paths = list_images(input_dir)
    if limit is not None and limit > 0:
        image_paths = image_paths[:limit]

    logger.info("Found %d source portraits in '%s'.", len(image_paths), input_dir)
    success_count = 0
    failure_count = 0

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            logger.warning("Failed to read image: %s", img_path)
            failure_count += 1
            continue

        kirkified_bgr, meta = kirkifier.kirkify_image(img_bgr)
        ext = img_path.suffix.lower() or ".png"
        out_img_path = out_path / f"{img_path.stem}_kirkified{ext}"
        cv2.imwrite(str(out_img_path), kirkified_bgr)

        caption_path = img_path.with_suffix(".txt")
        out_caption_path = out_path / f"{img_path.stem}_kirkified.txt"
        if caption_path.exists():
            shutil.copyfile(caption_path, out_caption_path)
        else:
            out_caption_path.write_text(DEFAULT_FALLBACK_CAPTION, encoding="utf-8")

        if meta.get("status") == "success":
            success_count += 1
        else:
            failure_count += 1

    logger.info(
        "Synthesis complete: %d kirkified, %d fallback/untransformed.",
        success_count,
        failure_count,
    )
    return {
        "total": len(image_paths),
        "success": success_count,
        "fallback": failure_count,
    }
