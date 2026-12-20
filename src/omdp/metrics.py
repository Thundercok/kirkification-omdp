"""Core quantitative evaluation modules for Organic Memetic Data Pollution (OMDP).

Implements:
1. Facial Proportion Ratio (FPR) via MediaPipe 468 FaceMesh + 2D Convex Hull.
2. Identity Leakage Score (ILS) via InsightFace ArcFace (buffalo_l) 512-D embeddings.
3. Distributional Quality via Clean-FID (clean-fid).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import ConvexHull

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.utils.common import list_images
from omdp.utils.landmarks import FACE_OVAL_INDICES, INNER_FACE_INDICES

logger = setup_logger("omdp.metrics")

try:
    from insightface.app import FaceAnalysis

    INSIGHTFACE_AVAILABLE = True
except ImportError:
    FaceAnalysis = None
    INSIGHTFACE_AVAILABLE = False

try:
    from cleanfid import fid as clean_fid

    CLEANFID_AVAILABLE = True
except ImportError:
    clean_fid = None
    CLEANFID_AVAILABLE = False


class FacialProportionRatioEvaluator:
    """Computes Facial Proportion Ratio (FPR):

        FPR(x) = Area(ConvexHull(F_inner)) / Area(ConvexHull(F_head))
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
    ):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
        )

    def compute_fpr(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Calculate FPR on a single BGR image."""
        h, w, _ = image_bgr.shape
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return {
                "detected": False,
                "fpr": None,
                "inner_area": None,
                "cranial_area": None,
            }

        face_landmarks = results.multi_face_landmarks[0]
        points = np.zeros((len(face_landmarks.landmark), 2), dtype=np.float32)
        for i, lm in enumerate(face_landmarks.landmark):
            points[i] = [lm.x * w, lm.y * h]

        inner_pts = points[INNER_FACE_INDICES]
        oval_pts = points[FACE_OVAL_INDICES]

        try:
            inner_hull = ConvexHull(inner_pts)
            cranial_hull = ConvexHull(oval_pts)

            inner_area = float(inner_hull.volume)
            cranial_area = float(cranial_hull.volume)

            if cranial_area <= 0:
                return {
                    "detected": False,
                    "fpr": None,
                    "inner_area": inner_area,
                    "cranial_area": cranial_area,
                }

            return {
                "detected": True,
                "fpr": float(inner_area / cranial_area),
                "inner_area": inner_area,
                "cranial_area": cranial_area,
            }
        except Exception as exc:
            logger.debug("ConvexHull computation failed: %s", exc)
            return {
                "detected": False,
                "fpr": None,
                "inner_area": None,
                "cranial_area": None,
            }


class IdentityLeakageEvaluator:
    """Computes Identity Leakage Score (ILS):

        ILS(x) = (e(x) . e_target) / (||e(x)||_2 * ||e_target||_2)

    using InsightFace ArcFace 512-D normalized embeddings.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        ctx_id: int = 0,
    ):
        self.available = INSIGHTFACE_AVAILABLE
        self.app: Any = None
        self.target_embedding: np.ndarray | None = None

        if self.available and FaceAnalysis is not None:
            try:
                self.app = FaceAnalysis(
                    name=model_name,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                self.app.prepare(ctx_id=ctx_id, det_size=det_size)
                logger.info("InsightFace model '%s' initialized.", model_name)
            except Exception as exc:
                logger.warning("InsightFace initialization failed (%s). Running in fallback mode.", exc)
                self.available = False
        elif not self.available:
            logger.warning("insightface not installed. ILS will report null.")

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Extract normalized 512-D ArcFace feature embedding."""
        if not self.available or self.app is None:
            return None

        faces = self.app.get(image_bgr)
        if not faces:
            return None

        primary_face = max(
            faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )
        emb = primary_face.embedding.astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        return emb

    def set_reference_target(self, target_images_dir: str | Path) -> bool:
        """Compute and cache centroid reference embedding e_target."""
        if not self.available:
            return False

        ref_paths = list_images(target_images_dir)
        if not ref_paths:
            logger.warning("No reference images found in: %s", target_images_dir)
            return False

        embeddings = []
        for path in ref_paths:
            img = cv2.imread(str(path))
            if img is not None:
                emb = self.extract_embedding(img)
                if emb is not None:
                    embeddings.append(emb)

        if not embeddings:
            logger.warning("Could not extract any valid face embeddings from reference images.")
            return False

        centroid = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(centroid))
        self.target_embedding = (centroid / norm) if norm > 1e-8 else centroid
        logger.info("Target reference embedding cached from %d reference portraits.", len(embeddings))
        return True

    def compute_ils(self, image_bgr: np.ndarray) -> float | None:
        """Compute cosine similarity against the cached reference target embedding."""
        if not self.available or self.target_embedding is None:
            return None

        emb = self.extract_embedding(image_bgr)
        if emb is None:
            return None

        return float(np.dot(emb, self.target_embedding))


class ComprehensiveMetricsPipeline:
    """Orchestrates FPR, ILS, and Clean-FID across image cohorts."""

    def __init__(self, config: OMDPConfig, target_dir: str | Path | None = None):
        self.config = config
        mp_cfg = config.metrics.mediapipe
        self.fpr_eval = FacialProportionRatioEvaluator(
            min_detection_confidence=mp_cfg.min_detection_confidence,
            max_num_faces=mp_cfg.max_num_faces,
            refine_landmarks=mp_cfg.refine_landmarks,
        )

        if_cfg = config.metrics.insightface
        self.ils_eval = IdentityLeakageEvaluator(
            model_name=if_cfg.model_name,
            det_size=if_cfg.det_size,
        )

        ref_target_dir = Path(target_dir or config.paths.reference_target_dir)
        if ref_target_dir.exists():
            self.ils_eval.set_reference_target(ref_target_dir)

    def evaluate_directory(
        self,
        eval_dir: str | Path,
        ref_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run FPR, ILS, and optional Clean-FID over all images in eval_dir."""
        eval_path = Path(eval_dir)
        image_paths = list_images(eval_path)

        fpr_values: list[float] = []
        ils_values: list[float] = []
        details: list[dict[str, Any]] = []

        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                continue

            fpr_res = self.fpr_eval.compute_fpr(img)
            ils_res = self.ils_eval.compute_ils(img)

            if fpr_res["detected"] and fpr_res["fpr"] is not None:
                fpr_values.append(fpr_res["fpr"])
            if ils_res is not None:
                ils_values.append(ils_res)

            details.append(
                {
                    "image_name": path.name,
                    "fpr": fpr_res["fpr"],
                    "ils": ils_res,
                    "face_detected": fpr_res["detected"],
                    "inner_area": fpr_res["inner_area"],
                    "cranial_area": fpr_res["cranial_area"],
                }
            )

        summary: dict[str, Any] = {
            "eval_dir": str(eval_path),
            "total_images": len(image_paths),
            "faces_detected": len(fpr_values),
            "fpr": {
                "mean": float(np.mean(fpr_values)) if fpr_values else None,
                "std": float(np.std(fpr_values)) if fpr_values else None,
                "median": float(np.median(fpr_values)) if fpr_values else None,
                "p25": float(np.percentile(fpr_values, 25)) if fpr_values else None,
                "p75": float(np.percentile(fpr_values, 75)) if fpr_values else None,
                "ci95": (
                    float(1.96 * np.std(fpr_values) / np.sqrt(len(fpr_values)))
                    if len(fpr_values) > 1
                    else None
                ),
            },
            "ils": {
                "mean": float(np.mean(ils_values)) if ils_values else None,
                "std": float(np.std(ils_values)) if ils_values else None,
                "median": float(np.median(ils_values)) if ils_values else None,
                "count": len(ils_values),
            },
            "details": details,
        }

        if ref_dir and Path(ref_dir).exists() and CLEANFID_AVAILABLE and clean_fid is not None:
            try:
                logger.info("Computing Clean-FID between '%s' and '%s'...", eval_path, ref_dir)
                fid_score = clean_fid.compute_fid(
                    str(eval_path),
                    str(ref_dir),
                    mode=self.config.metrics.clean_fid.mode,
                    num_workers=self.config.metrics.clean_fid.num_workers,
                )
                summary["fid"] = float(fid_score)
                logger.info("Clean-FID score: %.4f", fid_score)
            except Exception as exc:
                logger.warning("FID computation skipped: %s", exc)
                summary["fid"] = None
        else:
            if ref_dir and not CLEANFID_AVAILABLE:
                logger.warning("clean-fid not installed. FID skipped.")
            summary["fid"] = None

        return summary
