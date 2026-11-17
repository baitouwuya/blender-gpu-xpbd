# SPDX-License-Identifier: GPL-2.0-or-later
"""Bilingual (English / Simplified Chinese) translation catalog for GPU XPBD Cloth."""

from __future__ import annotations

from typing import Dict, Tuple

from .zh_hans import TRANSLATIONS as ZH_HANS_TRANSLATIONS

OPERATOR_MSGIDS: Tuple[str, ...] = (
    "Apply to Blender Global Language",
    "Bake GPU Cache (.pc2)",
    "Bake GPU Cloth Cache",
    "Cancel GPU Bake",
    "Cancel GPU Bake (ESC)",
    "Check GPU & Run 10k-Vert Benchmark",
    "Free Cache",
    "Free GPU Cache",
    "Live Drape",
    "Reset Live",
    "Reset Live Drape",
    "Save Current Pose as Shape Key",
    "Select UI Language",
    "Start Live GPU Drape",
    "Stop Live GPU Drape",
    "To Shape Key",
)

LOCALE_DICTS: Dict[str, Dict[str, str]] = {
    "zh_HANS": ZH_HANS_TRANSLATIONS,
}
