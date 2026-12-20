"""Lightweight common utilities with lazy ML imports for fast CLI startup."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


def ensure_dirs(*dirs: str | Path | None) -> None:
    """Create directories if they do not exist, ignoring empty or None paths."""
    for d in dirs:
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)


def list_images(directory: str | Path) -> list[Path]:
    """Return sorted image file paths in `directory` (case-insensitive extensions)."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across stdlib, NumPy (if installed), and PyTorch (if installed)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(device_setting: str = "auto") -> torch.device:
    """Resolve PyTorch execution device lazily."""
    import torch

    if device_setting == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if (
        device_setting == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    if device_setting == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device("cpu")
