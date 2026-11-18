# SPDX-License-Identifier: GPL-2.0-or-later
"""
Type-verified zero-copy ctypes binding to bin/gpu_xpbd.{dll,dylib,so} (Multi-Backend CUDA + Vulkan + macOS Metal Slot v1.7).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .mac_adapter import configure_macos_compute_env, native_library_filename

BACKEND_AUTO = 0
BACKEND_CUDA = 1
BACKEND_VULKAN = 2
BACKEND_METAL = 3

BACKEND_NAME_TO_ID = {
    "AUTO": BACKEND_AUTO,
    "CUDA": BACKEND_CUDA,
    "VULKAN": BACKEND_VULKAN,
    "METAL": BACKEND_METAL,
}
BACKEND_ID_TO_NAME = {
    BACKEND_CUDA: "CUDA",
    BACKEND_VULKAN: "VULKAN",
    BACKEND_METAL: "METAL",
}

EFF_NONE = 0
EFF_WIND = 1
EFF_FORCE = 2
EFF_VORTEX = 3
EFF_TURBULENCE = 4
EFF_HARMONIC = 5
MAX_FORCE_EFFECTORS = 16

EXPECTED_ABI_VERSION = 102
REQUIRED_NATIVE_SYMBOLS: tuple[str, ...] = (
    "gpuxpbd_abi_version",
    "gpuxpbd_sizeof_params",
    "gpuxpbd_sizeof_stats",
    "gpuxpbd_sizeof_garment_config",
    "gpuxpbd_sizeof_effector",
    "gpuxpbd_get_last_error",
    "gpuxpbd_query_device",
    "gpuxpbd_query_backend_device",
    "gpuxpbd_create",
    "gpuxpbd_create_multi",
    "gpuxpbd_create_multi_ex",
    "gpuxpbd_get_solver_backend",
    "gpuxpbd_destroy",
    "gpuxpbd_shutdown",
    "gpuxpbd_set_params",
    "gpuxpbd_set_garment_configs",
    "gpuxpbd_set_vertex_maps",
    "gpuxpbd_set_extra_vertex_maps",
    "gpuxpbd_set_collider_tri_props",
    "gpuxpbd_set_force_effectors",
    "gpuxpbd_set_garment_effector_masks",
    "gpuxpbd_set_pin_weights",
    "gpuxpbd_get_stats",
    "gpuxpbd_get_garment_max_stretch",
    "gpuxpbd_get_vertex_stretch_ratios",
    "gpuxpbd_reset_state",
    "gpuxpbd_step_frame",
)


class GpuXpbdParams(ctypes.Structure):
    _fields_ = [
        ("substeps", ctypes.c_int),
        ("constraint_iters", ctypes.c_int),
        ("frame_dt", ctypes.c_float),
        ("stretch_compliance", ctypes.c_float),
        ("bend_compliance", ctypes.c_float),
        ("sew_compliance", ctypes.c_float),
        ("pin_compliance", ctypes.c_float),
        ("shrink_factor", ctypes.c_float),
        ("sew_rest_scale", ctypes.c_float),
        ("sor_omega", ctypes.c_float),
        ("hard_pin_mode", ctypes.c_int),
        ("enable_tether", ctypes.c_int),
        ("tether_max_scale", ctypes.c_float),
        ("tether_stiffness", ctypes.c_float),
        ("gravity", ctypes.c_float * 3),
        ("damping", ctypes.c_float),
        ("max_speed", ctypes.c_float),
        ("sleep_threshold", ctypes.c_float),
        ("enable_wind", ctypes.c_int),
        ("wind_vel", ctypes.c_float * 3),
        ("air_drag", ctypes.c_float),
        ("air_lift", ctypes.c_float),
        ("enable_self_collision", ctypes.c_int),
        ("self_collision_interval", ctypes.c_int),
        ("cloth_thickness", ctypes.c_float),
        ("self_friction", ctypes.c_float),
        ("enable_body_collision", ctypes.c_int),
        ("collision_margin", ctypes.c_float),
        ("body_friction", ctypes.c_float),
        ("enable_ground", ctypes.c_int),
        ("ground_z", ctypes.c_float),
        ("ground_friction", ctypes.c_float),
        ("constraint_damping", ctypes.c_float),
        ("enable_pressure", ctypes.c_int),
        ("pressure", ctypes.c_float),
        ("volume_scale", ctypes.c_float),
        ("volume_compliance", ctypes.c_float),
        ("pad_params0", ctypes.c_int),
    ]


class GpuXpbdStats(ctypes.Structure):
    _fields_ = [
        ("num_render_verts", ctypes.c_int),
        ("num_sim_verts", ctypes.c_int),
        ("num_sim_tris", ctypes.c_int),
        ("num_stretch_constraints", ctypes.c_int),
        ("num_bend_constraints", ctypes.c_int),
        ("num_sew_constraints", ctypes.c_int),
        ("num_stretch_colors", ctypes.c_int),
        ("num_bend_colors", ctypes.c_int),
        ("num_collider_verts", ctypes.c_int),
        ("num_collider_tris", ctypes.c_int),
        ("using_native_cubin", ctypes.c_int),  # 1=CUBIN, 0=PTX, 2=SPIR-V, 3=METAL
        ("last_step_ms", ctypes.c_float),
        ("collider_welded_verts", ctypes.c_int),
        ("collider_open_edges", ctypes.c_int),
        ("collider_nonmanifold_edges", ctypes.c_int),
        ("collider_max_edge", ctypes.c_float),
        ("cloth_avg_edge", ctypes.c_float),
    ]


class GpuXpbdGarmentConfig(ctypes.Structure):
    _fields_ = [
        ("stretch_compliance", ctypes.c_float),
        ("bend_compliance", ctypes.c_float),
        ("sew_compliance", ctypes.c_float),
        ("pin_compliance", ctypes.c_float),
        ("shrink_factor", ctypes.c_float),
        ("sew_rest_scale", ctypes.c_float),
        ("sor_omega", ctypes.c_float),
        ("hard_pin_mode", ctypes.c_int),
        ("enable_tether", ctypes.c_int),
        ("tether_max_scale", ctypes.c_float),
        ("tether_stiffness", ctypes.c_float),
        ("avg_edge_length", ctypes.c_float),
        ("gravity", ctypes.c_float * 3),
        ("damping", ctypes.c_float),
        ("max_speed", ctypes.c_float),
        ("sleep_threshold", ctypes.c_float),
        ("enable_wind", ctypes.c_int),
        ("wind_vel", ctypes.c_float * 3),
        ("air_drag", ctypes.c_float),
        ("air_lift", ctypes.c_float),
        ("enable_self_collision", ctypes.c_int),
        ("collide_other_garments", ctypes.c_int),
        ("cloth_thickness", ctypes.c_float),
        ("self_friction", ctypes.c_float),
        ("enable_body_collision", ctypes.c_int),
        ("collision_margin", ctypes.c_float),
        ("body_friction", ctypes.c_float),
        ("enable_ground", ctypes.c_int),
        ("ground_z", ctypes.c_float),
        ("ground_friction", ctypes.c_float),
        ("constraint_damping", ctypes.c_float),
        ("enable_pressure", ctypes.c_int),
        ("pressure", ctypes.c_float),
        ("volume_scale", ctypes.c_float),
        ("volume_compliance", ctypes.c_float),
        ("rest_volume", ctypes.c_float),
    ]


class GpuXpbdForceEffector(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("garment_mask", ctypes.c_uint32),
        ("strength", ctypes.c_float),
        ("flow", ctypes.c_float),
        ("pos", ctypes.c_float * 3),
        ("size", ctypes.c_float),
        ("dir", ctypes.c_float * 3),
        ("noise", ctypes.c_float),
        ("min_dist", ctypes.c_float),
        ("max_dist", ctypes.c_float),
        ("falloff_exp", ctypes.c_float),
        ("phase", ctypes.c_float),
    ]


class EffectorPlan(list):
    """List of `GpuXpbdForceEffector` paired with an arbitrary-length per-garment effector bitmask array."""

    def __init__(
        self,
        effectors: Sequence[GpuXpbdForceEffector] = (),
        garment_masks: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(effectors)
        self.garment_masks: Optional[np.ndarray] = (
            np.ascontiguousarray(garment_masks, dtype=np.uint32) if garment_masks is not None else None
        )


@dataclass(frozen=True)
class GpuDeviceInfo:
    available: bool
    backend: str = "CUDA"
    name: str = ""
    major: int = 0
    minor: int = 0
    sm_count: int = 0
    vram_gb: float = 0.0
    driver_version: str = ""
    error: str = ""


_DLL_CACHE: Optional[ctypes.CDLL] = None


def validate_native_library_abi(lib: ctypes.CDLL, dll_path: Optional[Path] = None) -> None:
    """Strictly validates native library exported symbols, ABI version, and C struct sizes."""
    loc = f" ({dll_path.name})" if dll_path is not None else ""
    missing = [sym for sym in REQUIRED_NATIVE_SYMBOLS if not hasattr(lib, sym)]
    if missing:
        raise RuntimeError(
            f"Native library{loc} is missing required ABI v{EXPECTED_ABI_VERSION} symbol(s): "
            f"{', '.join(missing[:6])}{'...' if len(missing) > 6 else ''}. "
            f"Rebuild native binary via 'python build.py'."
        )

    lib.gpuxpbd_abi_version.argtypes = []
    lib.gpuxpbd_abi_version.restype = ctypes.c_int
    lib.gpuxpbd_sizeof_params.argtypes = []
    lib.gpuxpbd_sizeof_params.restype = ctypes.c_int
    lib.gpuxpbd_sizeof_stats.argtypes = []
    lib.gpuxpbd_sizeof_stats.restype = ctypes.c_int
    lib.gpuxpbd_sizeof_garment_config.argtypes = []
    lib.gpuxpbd_sizeof_garment_config.restype = ctypes.c_int
    lib.gpuxpbd_sizeof_effector.argtypes = []
    lib.gpuxpbd_sizeof_effector.restype = ctypes.c_int

    dll_abi = int(lib.gpuxpbd_abi_version())
    if dll_abi != EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"ABI version mismatch{loc}: Python expects ABI {EXPECTED_ABI_VERSION}, "
            f"native library reports ABI {dll_abi}. Rebuild native binary via 'python build.py'."
        )

    checks = (
        ("GpuXpbdParams", ctypes.sizeof(GpuXpbdParams), int(lib.gpuxpbd_sizeof_params())),
        ("GpuXpbdGarmentConfig", ctypes.sizeof(GpuXpbdGarmentConfig), int(lib.gpuxpbd_sizeof_garment_config())),
        ("GpuXpbdStats", ctypes.sizeof(GpuXpbdStats), int(lib.gpuxpbd_sizeof_stats())),
        ("GpuXpbdForceEffector", ctypes.sizeof(GpuXpbdForceEffector), int(lib.gpuxpbd_sizeof_effector())),
    )
    for sname, py_sz, c_sz in checks:
        if py_sz != c_sz:
            raise RuntimeError(
                f"ABI struct size mismatch on {sname}{loc}: Python={py_sz} vs native={c_sz}. "
                f"Rebuild native binary via 'python build.py'."
            )


def _load_dll() -> ctypes.CDLL:
    global _DLL_CACHE
    if _DLL_CACHE is not None:
        return _DLL_CACHE

    configure_macos_compute_env()
    dll_path = Path(__file__).resolve().parent.parent / "bin" / native_library_filename()
    if not dll_path.is_file():
        raise FileNotFoundError(f"Native GPU solver library not found: {dll_path}")

    lib = ctypes.CDLL(str(dll_path))
    validate_native_library_abi(lib, dll_path)

    lib.gpuxpbd_get_last_error.argtypes = []
    lib.gpuxpbd_get_last_error.restype = ctypes.c_char_p

    lib.gpuxpbd_query_device.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gpuxpbd_query_device.restype = ctypes.c_int

    lib.gpuxpbd_query_backend_device.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gpuxpbd_query_backend_device.restype = ctypes.c_int

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i_ptr = ctypes.POINTER(ctypes.c_int)

    lib.gpuxpbd_create.argtypes = [
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
        ctypes.c_int, i_ptr,
        f_ptr,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
    ]
    lib.gpuxpbd_create.restype = ctypes.c_void_p

    lib.gpuxpbd_create_multi.argtypes = [
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
        ctypes.c_int, i_ptr,
        f_ptr,
        ctypes.c_int, i_ptr, f_ptr, f_ptr,
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
    ]
    lib.gpuxpbd_create_multi.restype = ctypes.c_void_p

    lib.gpuxpbd_create_multi_ex.argtypes = [
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
        ctypes.c_int, i_ptr,
        f_ptr,
        ctypes.c_int, i_ptr, f_ptr, f_ptr,
        ctypes.c_int, f_ptr,
        ctypes.c_int, i_ptr,
        ctypes.c_int,
    ]
    lib.gpuxpbd_create_multi_ex.restype = ctypes.c_void_p

    lib.gpuxpbd_get_solver_backend.argtypes = [ctypes.c_void_p]
    lib.gpuxpbd_get_solver_backend.restype = ctypes.c_int

    lib.gpuxpbd_destroy.argtypes = [ctypes.c_void_p]
    lib.gpuxpbd_destroy.restype = None

    lib.gpuxpbd_shutdown.argtypes = []
    lib.gpuxpbd_shutdown.restype = ctypes.c_int

    lib.gpuxpbd_set_params.argtypes = [ctypes.c_void_p, ctypes.POINTER(GpuXpbdParams)]
    lib.gpuxpbd_set_params.restype = ctypes.c_int

    lib.gpuxpbd_set_garment_configs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(GpuXpbdGarmentConfig),
    ]
    lib.gpuxpbd_set_garment_configs.restype = ctypes.c_int

    lib.gpuxpbd_set_vertex_maps.argtypes = [ctypes.c_void_p, f_ptr, f_ptr, f_ptr, f_ptr]
    lib.gpuxpbd_set_vertex_maps.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_set_extra_vertex_maps"):
        lib.gpuxpbd_set_extra_vertex_maps.argtypes = [ctypes.c_void_p, f_ptr, f_ptr]
        lib.gpuxpbd_set_extra_vertex_maps.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_set_collider_tri_props"):
        lib.gpuxpbd_set_collider_tri_props.argtypes = [ctypes.c_void_p, ctypes.c_int, f_ptr]
        lib.gpuxpbd_set_collider_tri_props.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_set_force_effectors"):
        lib.gpuxpbd_set_force_effectors.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(GpuXpbdForceEffector),
        ]
        lib.gpuxpbd_set_force_effectors.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_set_garment_effector_masks"):
        lib.gpuxpbd_set_garment_effector_masks.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.gpuxpbd_set_garment_effector_masks.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_set_pin_weights"):
        lib.gpuxpbd_set_pin_weights.argtypes = [ctypes.c_void_p, f_ptr]
        lib.gpuxpbd_set_pin_weights.restype = ctypes.c_int

    lib.gpuxpbd_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(GpuXpbdStats)]
    lib.gpuxpbd_get_stats.restype = ctypes.c_int

    lib.gpuxpbd_get_garment_max_stretch.argtypes = [ctypes.c_void_p, ctypes.c_int, f_ptr]
    lib.gpuxpbd_get_garment_max_stretch.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_get_vertex_stretch_ratios"):
        lib.gpuxpbd_get_vertex_stretch_ratios.argtypes = [ctypes.c_void_p, ctypes.c_int, f_ptr]
        lib.gpuxpbd_get_vertex_stretch_ratios.restype = ctypes.c_int

    lib.gpuxpbd_reset_state.argtypes = [ctypes.c_void_p, f_ptr, f_ptr]
    lib.gpuxpbd_reset_state.restype = ctypes.c_int

    lib.gpuxpbd_step_frame.argtypes = [ctypes.c_void_p, f_ptr, f_ptr, f_ptr]
    lib.gpuxpbd_step_frame.restype = ctypes.c_int

    if hasattr(lib, "gpuxpbd_get_mapped_output_ptr"):
        lib.gpuxpbd_get_mapped_output_ptr.argtypes = [ctypes.c_void_p]
        lib.gpuxpbd_get_mapped_output_ptr.restype = f_ptr

    _DLL_CACHE = lib
    return lib


def get_last_error() -> str:
    try:
        lib = _load_dll()
        raw = lib.gpuxpbd_get_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""
    except Exception as exc:
        return str(exc)


def shutdown_native_runtime() -> bool:
    """Releases shared persistent native GPU driver singletons (e.g. Vulkan device/pipelines) when idle."""
    if _DLL_CACHE is None:
        return True
    try:
        return bool(_DLL_CACHE.gpuxpbd_shutdown())
    except Exception:
        return False


def resolve_backend_id(backend: str | int) -> int:
    if isinstance(backend, int):
        return backend
    return BACKEND_NAME_TO_ID.get(str(backend).upper(), BACKEND_AUTO)


def query_gpu_device(backend: str | int = "AUTO") -> GpuDeviceInfo:
    try:
        lib = _load_dll()
    except Exception as exc:
        return GpuDeviceInfo(available=False, error=str(exc))

    pref_id = resolve_backend_id(backend)
    resolved = ctypes.c_int(0)
    name_buf = ctypes.create_string_buffer(256)
    maj = ctypes.c_int()
    min_ = ctypes.c_int()
    sms = ctypes.c_int()
    vram = ctypes.c_ulonglong()
    drv = ctypes.c_int()

    ok = lib.gpuxpbd_query_backend_device(
        pref_id,
        ctypes.byref(resolved),
        name_buf, 256,
        ctypes.byref(maj), ctypes.byref(min_),
        ctypes.byref(sms), ctypes.byref(vram), ctypes.byref(drv),
    )
    if not ok:
        return GpuDeviceInfo(available=False, error=get_last_error())

    drv_str = f"{drv.value // 1000}.{(drv.value % 1000) // 10}"
    b_name = BACKEND_ID_TO_NAME.get(resolved.value, "CUDA")
    return GpuDeviceInfo(
        available=True,
        backend=b_name,
        name=name_buf.value.decode("utf-8", errors="replace"),
        major=maj.value,
        minor=min_.value,
        sm_count=sms.value,
        vram_gb=vram.value / (1024.0 ** 3),
        driver_version=drv_str,
    )


def _as_f32_ptr(arr: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], Optional[ctypes.POINTER(ctypes.c_float)]]:
    if arr is None or arr.size == 0:
        return None, None
    contig = np.ascontiguousarray(arr, dtype=np.float32)
    return contig, contig.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _as_i32_ptr(arr: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], Optional[ctypes.POINTER(ctypes.c_int)]]:
    if arr is None or arr.size == 0:
        return None, None
    contig = np.ascontiguousarray(arr, dtype=np.int32)
    return contig, contig.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


class GpuClothSolver:
    """Managed Multi-Backend GPU XPBD Cloth & Garment Solver session (CUDA / Vulkan / Metal slot)."""

    def __init__(
        self,
        rest_positions: np.ndarray,
        triangles: np.ndarray,
        sewing_edges: Optional[np.ndarray] = None,
        pin_weights: Optional[np.ndarray] = None,
        fabric_density: float = 0.20,
        weld_tolerance: float = 1e-4,
        collider_verts: Optional[np.ndarray] = None,
        collider_tris: Optional[np.ndarray] = None,
        stretch_compliance_mult: Optional[np.ndarray] = None,
        bend_compliance_mult: Optional[np.ndarray] = None,
        thickness_mult: Optional[np.ndarray] = None,
        friction_mult: Optional[np.ndarray] = None,
        shrink_mult: Optional[np.ndarray] = None,
        mass_mult: Optional[np.ndarray] = None,
        collider_tri_props: Optional[np.ndarray] = None,
        garment_ids: Optional[np.ndarray] = None,
        garment_densities: Optional[Sequence[float]] = None,
        garment_weld_tols: Optional[Sequence[float]] = None,
        backend: str | int = "AUTO",
    ) -> None:
        self._lib = _load_dll()
        self._handle: Optional[int] = None

        rest_c, rest_p = _as_f32_ptr(rest_positions)
        tri_c, tri_p = _as_i32_ptr(triangles)
        if rest_c is None or tri_c is None:
            raise ValueError("Garment mesh must contain vertices and triangles.")

        self.num_render_verts = int(rest_c.shape[0])
        num_tris = int(tri_c.shape[0])

        sew_c, sew_p = _as_i32_ptr(sewing_edges)
        num_sew = int(sew_c.shape[0]) if sew_c is not None else 0

        pin_c, pin_p = _as_f32_ptr(pin_weights)

        cv_c, cv_p = _as_f32_ptr(collider_verts)
        ct_c, ct_p = _as_i32_ptr(collider_tris)
        num_cv = int(cv_c.shape[0]) if cv_c is not None else 0
        num_ct = int(ct_c.shape[0]) if ct_c is not None else 0
        self.num_collider_verts = num_cv
        self.num_collider_tris = num_ct

        n_g = len(garment_densities) if garment_densities is not None else 1
        gid_c, gid_p = _as_i32_ptr(garment_ids)
        den_arr = np.asarray(
            garment_densities if garment_densities is not None else [fabric_density] * n_g,
            dtype=np.float32,
        )
        wtol_arr = np.asarray(
            garment_weld_tols if garment_weld_tols is not None else [weld_tolerance] * n_g,
            dtype=np.float32,
        )
        den_c, den_p = _as_f32_ptr(den_arr)
        wtol_c, wtol_p = _as_f32_ptr(wtol_arr)
        self.num_garments = int(n_g)

        pref_id = resolve_backend_id(backend)
        handle = self._lib.gpuxpbd_create_multi_ex(
            self.num_render_verts, rest_p,
            num_tris, tri_p,
            num_sew, sew_p,
            pin_p,
            self.num_garments, gid_p, den_p, wtol_p,
            num_cv, cv_p,
            num_ct, ct_p,
            pref_id,
        )

        if not handle:
            raise RuntimeError(f"Failed to create GPU XPBD solver ({backend}): {get_last_error()}")
        self._handle = handle
        b_id = self._lib.gpuxpbd_get_solver_backend(handle)
        self.active_backend: str = BACKEND_ID_TO_NAME.get(b_id, "CUDA")
        uma_fn = getattr(self._lib, "gpuxpbd_get_mapped_output_ptr", None)
        uma_ptr = uma_fn(handle) if (uma_fn is not None and self.num_render_verts > 0) else None
        if uma_ptr:
            self._out_buf = np.ctypeslib.as_array(uma_ptr, shape=(self.num_render_verts, 3))
        else:
            self._out_buf = np.empty((self.num_render_verts, 3), dtype=np.float32)
        self._out_readonly = self._out_buf.view()
        self._out_readonly.flags.writeable = False
        self._stretch_buf = np.ones(self.num_garments, dtype=np.float32)
        self._stretch_readonly = self._stretch_buf.view()
        self._stretch_readonly.flags.writeable = False
        self._vert_stretch_buf = np.ones(self.num_render_verts, dtype=np.float32)
        self._vert_stretch_readonly = self._vert_stretch_buf.view()
        self._vert_stretch_readonly.flags.writeable = False

        if any(
            m is not None
            for m in (stretch_compliance_mult, bend_compliance_mult, thickness_mult, friction_mult)
        ):
            self.set_vertex_maps(
                stretch_compliance_mult=stretch_compliance_mult,
                bend_compliance_mult=bend_compliance_mult,
                thickness_mult=thickness_mult,
                friction_mult=friction_mult,
            )
        if shrink_mult is not None or mass_mult is not None:
            self.set_extra_vertex_maps(shrink_mult=shrink_mult, mass_mult=mass_mult)
        if collider_tri_props is not None and self.num_collider_tris > 0:
            self.set_collider_tri_props(collider_tri_props)

    def close(self) -> None:
        if self._handle:
            empty_out = np.empty((0, 3), dtype=np.float32)
            empty_out.flags.writeable = False
            self._out_readonly = empty_out
            self._out_buf = np.empty((0, 3), dtype=np.float32)
            self._lib.gpuxpbd_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GpuClothSolver":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_params(self, params: GpuXpbdParams) -> None:
        if not self._handle:
            raise RuntimeError("Solver is closed")
        if not self._lib.gpuxpbd_set_params(self._handle, ctypes.byref(params)):
            raise RuntimeError(f"gpuxpbd_set_params failed: {get_last_error()}")

    def set_garment_configs(self, configs: Sequence[GpuXpbdGarmentConfig]) -> None:
        if not self._handle:
            raise RuntimeError("Solver is closed")
        n = len(configs)
        if n != self.num_garments:
            raise ValueError(f"Expected {self.num_garments} GpuXpbdGarmentConfig items, got {n}")
        c_arr = (GpuXpbdGarmentConfig * n)(*configs)
        if not self._lib.gpuxpbd_set_garment_configs(self._handle, n, c_arr):
            raise RuntimeError(f"gpuxpbd_set_garment_configs failed: {get_last_error()}")

    def set_vertex_maps(
        self,
        stretch_compliance_mult: Optional[np.ndarray] = None,
        bend_compliance_mult: Optional[np.ndarray] = None,
        thickness_mult: Optional[np.ndarray] = None,
        friction_mult: Optional[np.ndarray] = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError("Solver is closed")
        for name, arr in (
            ("stretch_compliance_mult", stretch_compliance_mult),
            ("bend_compliance_mult", bend_compliance_mult),
            ("thickness_mult", thickness_mult),
            ("friction_mult", friction_mult),
        ):
            if arr is not None and arr.size != self.num_render_verts:
                raise ValueError(
                    f"{name} length ({arr.size}) must equal num_render_verts ({self.num_render_verts})"
                )
        sc_c, sc_p = _as_f32_ptr(stretch_compliance_mult)
        bc_c, bc_p = _as_f32_ptr(bend_compliance_mult)
        tm_c, tm_p = _as_f32_ptr(thickness_mult)
        fm_c, fm_p = _as_f32_ptr(friction_mult)
        if not self._lib.gpuxpbd_set_vertex_maps(self._handle, sc_p, bc_p, tm_p, fm_p):
            raise RuntimeError(f"gpuxpbd_set_vertex_maps failed: {get_last_error()}")

    def set_extra_vertex_maps(
        self,
        shrink_mult: Optional[np.ndarray] = None,
        mass_mult: Optional[np.ndarray] = None,
    ) -> None:
        """Uploads per-vertex `Shrink` rest-length multipliers and/or `Mass` multipliers onto GPU."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        fn = getattr(self._lib, "gpuxpbd_set_extra_vertex_maps", None)
        if fn is None:
            return
        for name, arr in (("shrink_mult", shrink_mult), ("mass_mult", mass_mult)):
            if arr is not None and arr.size != self.num_render_verts:
                raise ValueError(
                    f"{name} length ({arr.size}) must equal num_render_verts ({self.num_render_verts})"
                )
        sh_c, sh_p = _as_f32_ptr(shrink_mult)
        mm_c, mm_p = _as_f32_ptr(mass_mult)
        if not fn(self._handle, sh_p, mm_p):
            raise RuntimeError(f"gpuxpbd_set_extra_vertex_maps failed: {get_last_error()}")

    def set_collider_tri_props(self, tri_props: Optional[np.ndarray] = None) -> None:
        """Uploads per-collider-triangle `(margin, friction)` overrides (`< 0` = inherit garment default)."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        fn = getattr(self._lib, "gpuxpbd_set_collider_tri_props", None)
        if fn is None or self.num_collider_tris <= 0:
            return
        if tri_props is not None:
            if tri_props.shape != (self.num_collider_tris, 2):
                raise ValueError(
                    f"tri_props shape {tri_props.shape} must equal ({self.num_collider_tris}, 2)"
                )
            tp_c, tp_p = _as_f32_ptr(tri_props)
        else:
            tp_c, tp_p = None, None
        if not fn(self._handle, self.num_collider_tris, tp_p):
            raise RuntimeError(f"gpuxpbd_set_collider_tri_props failed: {get_last_error()}")

    def set_force_effectors(
        self,
        effectors: Sequence[GpuXpbdForceEffector] = (),
        *,
        garment_effector_masks: Optional[np.ndarray] = None,
    ) -> None:
        """Uploads up to `MAX_FORCE_EFFECTORS` spatial Force Field effectors and per-garment ownership masks."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        if len(effectors) > MAX_FORCE_EFFECTORS:
            raise ValueError(
                f"Active Force Field effectors ({len(effectors)}) exceed MAX_FORCE_EFFECTORS ({MAX_FORCE_EFFECTORS})"
            )
        fn = getattr(self._lib, "gpuxpbd_set_force_effectors", None)
        if fn is None:
            return
        mask_arr = (
            garment_effector_masks
            if garment_effector_masks is not None
            else getattr(effectors, "garment_masks", None)
        )
        m_fn = getattr(self._lib, "gpuxpbd_set_garment_effector_masks", None)
        if m_fn is not None:
            if mask_arr is not None:
                m_c = np.ascontiguousarray(mask_arr, dtype=np.uint32)
                if m_c.size != self.num_garments:
                    raise ValueError(
                        f"garment_effector_masks length ({m_c.size}) must equal num_garments ({self.num_garments})"
                    )
                m_p = m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                if not m_fn(self._handle, self.num_garments, m_p):
                    raise RuntimeError(f"gpuxpbd_set_garment_effector_masks failed: {get_last_error()}")
            else:
                if not m_fn(self._handle, 0, None):
                    raise RuntimeError(f"gpuxpbd_set_garment_effector_masks(reset) failed: {get_last_error()}")

        n = len(effectors)
        if n <= 0:
            if not fn(self._handle, 0, None):
                raise RuntimeError(f"gpuxpbd_set_force_effectors(0) failed: {get_last_error()}")
            return
        c_arr = (GpuXpbdForceEffector * n)(*effectors)
        if not fn(self._handle, n, c_arr):
            raise RuntimeError(f"gpuxpbd_set_force_effectors failed: {get_last_error()}")

    def set_pin_weights(self, pin_weights: Optional[np.ndarray]) -> None:
        """Dynamically updates per-vertex pin weights `[0..1]` on GPU without rebuilding topology."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        fn = getattr(self._lib, "gpuxpbd_set_pin_weights", None)
        if fn is None:
            return
        if pin_weights is not None and pin_weights.size != self.num_render_verts:
            raise ValueError(
                f"pin_weights length ({pin_weights.size}) must equal num_render_verts ({self.num_render_verts})"
            )
        pw_c, pw_p = _as_f32_ptr(pin_weights)
        if not fn(self._handle, pw_p):
            raise RuntimeError(f"gpuxpbd_set_pin_weights failed: {get_last_error()}")

    def reset(
        self,
        initial_render_positions: Optional[np.ndarray] = None,
        initial_collider_positions: Optional[np.ndarray] = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError("Solver is closed")
        rp_c, rp_p = _as_f32_ptr(initial_render_positions)
        cp_c, cp_p = _as_f32_ptr(initial_collider_positions)
        if not self._lib.gpuxpbd_reset_state(self._handle, rp_p, cp_p):
            raise RuntimeError(f"gpuxpbd_reset_state failed: {get_last_error()}")

    def step_frame(
        self,
        pin_target_curr: Optional[np.ndarray] = None,
        collider_verts_curr: Optional[np.ndarray] = None,
        *,
        copy: bool = False,
    ) -> np.ndarray:
        """
        Advances 1 simulation frame on GPU.
        Returns a zero-copy read-only view valid until the next `step_frame()` call unless `copy=True`.
        """
        if not self._handle:
            raise RuntimeError("Solver is closed")
        pin_c, pin_p = _as_f32_ptr(pin_target_curr)
        col_c, col_p = _as_f32_ptr(collider_verts_curr)
        out_p = self._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        ok = self._lib.gpuxpbd_step_frame(self._handle, pin_p, col_p, out_p)
        if not ok:
            raise RuntimeError(f"gpuxpbd_step_frame failed: {get_last_error()}")
        return self._out_buf.copy() if copy else self._out_readonly

    def get_garment_max_stretch(self, *, copy: bool = False) -> np.ndarray:
        """Returns per-garment peak stretch ratios (read-only view reused across steps unless `copy=True`)."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        st_p = self._stretch_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._lib.gpuxpbd_get_garment_max_stretch(self._handle, self.num_garments, st_p)
        return self._stretch_buf.copy() if copy else self._stretch_readonly

    def get_vertex_stretch_ratios(self, *, copy: bool = False) -> np.ndarray:
        """Reads GPU-computed per-render-vertex peak stretch ratios (`>= 1.0`) on demand."""
        if not self._handle:
            raise RuntimeError("Solver is closed")
        fn = getattr(self._lib, "gpuxpbd_get_vertex_stretch_ratios", None)
        if fn is None:
            return self._vert_stretch_buf.copy() if copy else self._vert_stretch_readonly
        vs_p = self._vert_stretch_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if not fn(self._handle, self.num_render_verts, vs_p):
            raise RuntimeError(f"gpuxpbd_get_vertex_stretch_ratios failed: {get_last_error()}")
        return self._vert_stretch_buf.copy() if copy else self._vert_stretch_readonly

    def get_stats(self) -> GpuXpbdStats:
        if not self._handle:
            raise RuntimeError("Solver is closed")
        st = GpuXpbdStats()
        self._lib.gpuxpbd_get_stats(self._handle, ctypes.byref(st))
        return st
