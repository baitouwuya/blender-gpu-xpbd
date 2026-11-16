# SPDX-License-Identifier: GPL-2.0-or-later
"""
Physically calibrated fabric presets for garments & cloth in Blender 5.3.
"""

from __future__ import annotations

from typing import Dict, Any

FABRIC_PRESETS: Dict[str, Dict[str, Any]] = {
    "SILK": {
        "label": "Silk / Chiffon (丝绸轻纱)",
        "description": "Ultra-light flowing silk, hanfu wide sleeves, ribbons, and sheer scarves",
        "fabric_density": 0.07,
        "stretch_compliance": 1e-6,
        "bend_compliance": 0.25,
        "damping": 0.85,
        "cloth_thickness": 0.0018,
        "body_friction": 0.20,
        "self_friction": 0.12,
        "shrink_factor": 1.0,
        "tether_max_scale": 1.06,
        "air_drag": 0.85,
        "air_lift": 0.22,
    },
    "COTTON": {
        "label": "Cotton T-Shirt (日常棉质)",
        "description": "Balanced everyday shirts, dresses, trousers, and casual garments",
        "fabric_density": 0.18,
        "stretch_compliance": 5e-6,
        "bend_compliance": 0.04,
        "damping": 1.40,
        "cloth_thickness": 0.0035,
        "body_friction": 0.38,
        "self_friction": 0.28,
        "shrink_factor": 1.0,
        "tether_max_scale": 1.06,
        "air_drag": 0.45,
        "air_lift": 0.10,
    },
    "PLEATED_UNIFORM": {
        "label": "Pleated Skirt / Wool (百褶裙/制服呢)",
        "description": "Crisp 3D pleat angle memory and anti-stretch hem stability for idol/JK skirts",
        "fabric_density": 0.24,
        "stretch_compliance": 5e-7,
        "bend_compliance": 0.0015,
        "damping": 1.60,
        "cloth_thickness": 0.0025,
        "body_friction": 0.32,
        "self_friction": 0.22,
        "shrink_factor": 1.0,
        "tether_max_scale": 1.04,
        "air_drag": 0.40,
        "air_lift": 0.08,
    },
    "DENIM_COAT": {
        "label": "Denim / Techwear Coat (牛仔/厚外套)",
        "description": "Heavyweight structured jackets, denim jeans, and techwear coats",
        "fabric_density": 0.42,
        "stretch_compliance": 1e-7,
        "bend_compliance": 0.0004,
        "damping": 2.00,
        "cloth_thickness": 0.0035,
        "body_friction": 0.45,
        "self_friction": 0.35,
        "shrink_factor": 1.0,
        "tether_max_scale": 1.03,
        "air_drag": 0.25,
        "air_lift": 0.05,
    },
    "KNIT_STRETCH": {
        "label": "Elastic Knitwear (弹力针织)",
        "description": "Form-fitting sweaters, sportswear, and gently shrinking stretch fabrics",
        "fabric_density": 0.20,
        "stretch_compliance": 8e-5,
        "bend_compliance": 0.08,
        "damping": 1.80,
        "cloth_thickness": 0.0022,
        "body_friction": 0.45,
        "self_friction": 0.30,
        "shrink_factor": 0.97,
        "tether_max_scale": 1.15,
        "air_drag": 0.35,
        "air_lift": 0.06,
    },
    "LEATHER": {
        "label": "Leather / Heavy Cape (皮革/重披风)",
        "description": "High bending stiffness leather armor skirts, belts, and heavy cloaks",
        "fabric_density": 0.55,
        "stretch_compliance": 5e-8,
        "bend_compliance": 0.0001,
        "damping": 2.40,
        "cloth_thickness": 0.0040,
        "body_friction": 0.50,
        "self_friction": 0.40,
        "shrink_factor": 1.0,
        "tether_max_scale": 1.02,
        "air_drag": 0.30,
        "air_lift": 0.05,
    },
}

PRESET_ENUM_ITEMS = [
    (key, data["label"], data["description"])
    for key, data in FABRIC_PRESETS.items()
]
