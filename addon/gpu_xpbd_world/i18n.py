# SPDX-License-Identifier: GPL-2.0-or-later
"""
Bilingual (English / Simplified Chinese) i18n engine for GPU XPBD World (Blender 5.3+).

Supports:
  1. Native Blender `bpy.app.translations` integration (`AUTO` mode, default),
     automatically translating all Panels, RNA Properties, Tooltips, Presets,
     Operator search entries, and Status Reports according to Blender's
     `Preferences > Interface > Translation` setting.
  2. Explicit per-user Addon UI Language override (`en_US` / `zh_HANS`) via Addon
     Preferences or the 3D Viewport `GPU Cloth` header language popover — allowing
     artists to switch the solver UI between Chinese and English independently of
     Blender's global interface language.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import bpy

from .locales import LOCALE_DICTS, OPERATOR_MSGIDS

ADDON_DOMAIN: str = __package__ or "gpu_xpbd_world"

LANGUAGE_ENUM_ITEMS: Tuple[Tuple[str, str, str], ...] = (
    (
        "AUTO",
        "Automatic (Follow Blender)",
        "Follow Blender's Interface > Translation language setting automatically",
    ),
    ("en_US", "English", "Display GPU XPBD World UI in English"),
    ("zh_HANS", "简体中文", "使用简体中文显示 GPU XPBD 布料求解器界面"),
)

SUPPORTED_LOCALE_CODES: Tuple[str, ...] = tuple(
    code for code, _label, _desc in LANGUAGE_ENUM_ITEMS if code not in ("AUTO", "en_US")
)

_FALLBACK_UI_LANGUAGE: str = "AUTO"
_REGISTERED_DOMAIN: Optional[str] = None
_ENUM_CACHE: Dict[Tuple[str, str], Tuple[Tuple[str, str, str], ...]] = {}
_BLENDER_DICT_CACHE: Optional[Dict[str, Dict[Tuple[str, str], str]]] = None


def get_ui_language() -> str:
    """Return active addon language override ('AUTO', 'en_US', 'zh_HANS', ...)."""
    try:
        prefs = getattr(bpy.context, "preferences", None)
        if prefs is not None:
            addon_entry = prefs.addons.get(ADDON_DOMAIN)
            if addon_entry is not None and getattr(addon_entry, "preferences", None) is not None:
                val = getattr(addon_entry.preferences, "ui_language", "")
                if val:
                    return str(val)
    except Exception:
        pass
    return _FALLBACK_UI_LANGUAGE


def set_ui_language(lang_code: str) -> None:
    """Set active addon language override in AddonPreferences (with standalone fallback)."""
    global _FALLBACK_UI_LANGUAGE
    valid_codes = {item[0] for item in LANGUAGE_ENUM_ITEMS}
    if lang_code not in valid_codes:
        raise ValueError(f"Unsupported language code: {lang_code}")
    _FALLBACK_UI_LANGUAGE = lang_code
    try:
        prefs = getattr(bpy.context, "preferences", None)
        if prefs is not None:
            addon_entry = prefs.addons.get(ADDON_DOMAIN)
            if addon_entry is not None and getattr(addon_entry, "preferences", None) is not None:
                addon_entry.preferences.ui_language = lang_code
    except Exception:
        pass


def effective_locale() -> str:
    """Resolve effective locale code ('en_US', 'zh_HANS', etc.) for current UI state."""
    ui_lang = get_ui_language()
    if ui_lang != "AUTO":
        return ui_lang
    loc = getattr(bpy.app.translations, "locale", "en_US") or "en_US"
    return loc


def tr_for_locale(msgid: str, locale_code: str) -> str:
    """Look up `msgid` directly in `locale_code` dictionary (returns `msgid` for English or missing)."""
    if not msgid or locale_code in ("", "en_US", "C"):
        return msgid
    table = LOCALE_DICTS.get(locale_code)
    if table is not None:
        return table.get(msgid, msgid)
    if locale_code.startswith("zh"):
        zh_table = LOCALE_DICTS.get("zh_HANS")
        if zh_table is not None:
            return zh_table.get(msgid, msgid)
    return msgid


def tr_iface(msgid: str, ctx: str = "*") -> str:
    """Translate an interface label or dynamic status template."""
    if not msgid:
        return msgid
    ui_lang = get_ui_language()
    if ui_lang == "AUTO":
        return bpy.app.translations.pgettext_iface(msgid, ctx)
    return tr_for_locale(msgid, ui_lang)


def tr_tip(msgid: str) -> str:
    """Translate a tooltip description."""
    if not msgid:
        return msgid
    ui_lang = get_ui_language()
    if ui_lang == "AUTO":
        return bpy.app.translations.pgettext_tip(msgid)
    return tr_for_locale(msgid, ui_lang)


def tr_rpt(msgid: str) -> str:
    """Translate an operator status/error report template."""
    if not msgid:
        return msgid
    ui_lang = get_ui_language()
    if ui_lang == "AUTO":
        return bpy.app.translations.pgettext_rpt(msgid)
    return tr_for_locale(msgid, ui_lang)


def make_translated_enum_callback(
    enum_id: str,
    base_items: Sequence[Tuple[str, str, str]],
) -> Callable:
    """
    Create a zero-allocation, GC-safe Blender `EnumProperty(items=...)` callback.
    Caches all localized `(identifier, name, description)` tuples permanently at module
    scope so Blender's C RNA layer never holds dangling temporary string pointers.
    """
    frozen_base: Tuple[Tuple[str, str, str], ...] = tuple(
        (str(ident), str(label), str(desc)) for ident, label, desc in base_items
    )
    _ENUM_CACHE[(enum_id, "AUTO")] = frozen_base
    _ENUM_CACHE[(enum_id, "en_US")] = frozen_base

    def _items_cb(_self, _context) -> Tuple[Tuple[str, str, str], ...]:
        lang = get_ui_language()
        key = (enum_id, lang)
        cached = _ENUM_CACHE.get(key)
        if cached is not None:
            return cached
        built = tuple(
            (ident, tr_for_locale(label, lang), tr_for_locale(desc, lang))
            for ident, label, desc in frozen_base
        )
        _ENUM_CACHE[key] = built
        return built

    return _items_cb


def build_blender_translations_dict() -> Dict[str, Dict[Tuple[str, str], str]]:
    """Build `bpy.app.translations` dictionary covering both `'*'` and `'Operator'` contexts."""
    global _BLENDER_DICT_CACHE
    if _BLENDER_DICT_CACHE is not None:
        return _BLENDER_DICT_CACHE

    op_set = set(OPERATOR_MSGIDS)
    out: Dict[str, Dict[Tuple[str, str], str]] = {}
    for locale_code, msg_map in LOCALE_DICTS.items():
        ctx_map: Dict[Tuple[str, str], str] = {}
        for msgid, translated in msg_map.items():
            ctx_map[("*", msgid)] = translated
            if msgid in op_set:
                ctx_map[("Operator", msgid)] = translated
        out[locale_code] = ctx_map

    _BLENDER_DICT_CACHE = out
    return out


def register_translations() -> None:
    """Register multilingual dictionary with `bpy.app.translations` (idempotent)."""
    global _REGISTERED_DOMAIN
    unregister_translations()
    bpy.app.translations.register(ADDON_DOMAIN, build_blender_translations_dict())
    _REGISTERED_DOMAIN = ADDON_DOMAIN


def unregister_translations() -> None:
    """Safely unregister multilingual dictionary from `bpy.app.translations`."""
    global _REGISTERED_DOMAIN
    domain = _REGISTERED_DOMAIN or ADDON_DOMAIN
    try:
        bpy.app.translations.unregister(domain)
    except ValueError:
        pass
    _REGISTERED_DOMAIN = None
