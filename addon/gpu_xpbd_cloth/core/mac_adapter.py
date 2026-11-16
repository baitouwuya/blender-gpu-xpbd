# SPDX-License-Identifier: GPL-2.0-or-later
"""
Cross-platform library discovery & macOS Apple Silicon (MoltenVK / Metal) adapter hooks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple


def native_library_filename() -> str:
    if sys.platform == "win32":
        return "gpu_xpbd.dll"
    if sys.platform == "darwin":
        return "libgpu_xpbd.dylib"
    return "libgpu_xpbd.so"


def configure_macos_compute_env() -> None:
    """Auto-configure MoltenVK ICD discovery on macOS if Vulkan SDK or Homebrew MoltenVK is installed."""
    if sys.platform != "darwin":
        return
    if os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"):
        return

    candidate_icds = (
        Path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json"),
        Path("/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json"),
        Path("/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json"),
        Path("/usr/local/share/vulkan/icd.d/MoltenVK_icd.json"),
    )
    for icd in candidate_icds:
        if icd.is_file():
            os.environ["VK_ICD_FILENAMES"] = str(icd)
            break


def backend_enum_items() -> List[Tuple[str, str, str]]:
    items: List[Tuple[str, str, str]] = [
        (
            "AUTO",
            "Auto (CUDA -> Vulkan)",
            "Prefer NVIDIA CUDA fast path when available; automatically fall back to universal Vulkan Compute",
        ),
        (
            "CUDA",
            "CUDA (NVIDIA Fast Path)",
            "NVIDIA CUDA Driver API with native SASS CUBIN, CUDA Graph single-submit, and pinned async DMA",
        ),
        (
            "VULKAN",
            "Vulkan Compute (Universal GPU)",
            "Cross-vendor Vulkan 1.1+ SPIR-V compute pipelines & reusable CommandBuffer (AMD / Intel / NVIDIA / MoltenVK)",
        ),
    ]
    if sys.platform == "darwin":
        items.append(
            (
                "METAL",
                "Metal (macOS Reserved)",
                "Reserved Apple Silicon native Metal compute slot (use Auto / Vulkan MoltenVK until compiled)",
            )
        )
    return items
