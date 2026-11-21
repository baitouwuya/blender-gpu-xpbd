# SPDX-License-Identifier: GPL-2.0-or-later
"""Native Metal/CUDA liquid API (ABI v3), versioned independently of the cloth ABI."""

from __future__ import annotations

import ctypes as C
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Sequence

import numpy as np

FLUID_MAX_PARTICLES = 300_000
FLUID_MAX_CELLS = 4 * 1024 * 1024
FLUID_MAX_BODIES = 16
FLUID_MAX_OUTFLOWS = 16
FLUID_ABI_VERSION = 3
FLUID_BACKEND_NAME = "Metal" if sys.platform == "darwin" else "CUDA"
FLUID_MIN_SPHERE_RADIUS = 2.0  # In particle spacings, as in fluid_types.h.
FLUID_SPHERE_CLEARANCE = 0.5
FLUID_OBSTACLE_CLEARANCE = 0.5
FLUID_MIN_DENSITY_RATIO = 0.05
FLUID_MAX_DENSITY_RATIO = 20.0
FLUID_INACTIVE_Z = -16.0

FLUID_BODY_SPHERE = 0
FLUID_BODY_MESH = 1

_Vec3 = C.c_float * 3
_Quat = C.c_float * 4
_Mat3 = C.c_float * 9
_FloatPtr = C.POINTER(C.c_float)
_IntPtr = C.POINTER(C.c_int)


class FluidParams(C.Structure):
    _fields_ = [
        ("spacing", C.c_float),
        ("frame_dt", C.c_float),
        ("lower", _Vec3),
        ("upper", _Vec3),
        ("gravity", _Vec3),
        ("initial_velocity", _Vec3),
        ("compliance", C.c_float),
        ("viscosity", C.c_float),
        ("vorticity", C.c_float),
        ("surface_tension", C.c_float),
        ("obstacle_friction", C.c_float),
        ("obstacle_margin", C.c_float),
        ("substeps", C.c_int),
        ("iterations", C.c_int),
    ]

    def __init__(
        self,
        spacing: float = 0.075,
        frame_dt: float = 1.0 / 24.0,
        lower=(0.0, 0.0, 0.0),
        upper=(1.0, 1.0, 1.0),
        gravity=(0.0, 0.0, -9.81),
        initial_velocity=(0.0, 0.0, 0.0),
        compliance: float = 1e-6,
        viscosity: float = 0.08,
        substeps: int = 5,
        iterations: int = 3,
        *,
        vorticity: float = 0.0,
        surface_tension: float = 0.0,
        obstacle_friction: float = 0.0,
        obstacle_margin: float = 0.0,
    ) -> None:
        super().__init__(
            spacing=spacing,
            frame_dt=frame_dt,
            lower=_Vec3(*lower),
            upper=_Vec3(*upper),
            gravity=_Vec3(*gravity),
            initial_velocity=_Vec3(*initial_velocity),
            compliance=compliance,
            viscosity=viscosity,
            vorticity=vorticity,
            surface_tension=surface_tension,
            obstacle_friction=obstacle_friction,
            obstacle_margin=obstacle_margin,
            substeps=int(substeps),
            iterations=int(iterations),
        )


class FluidSphere(C.Structure):
    """Analytical sphere rigid body; density is relative to the liquid."""

    _fields_ = [
        ("center", _Vec3),
        ("radius", C.c_float),
        ("density_ratio", C.c_float),
    ]

    def __init__(
        self,
        center=(0.0, 0.0, 0.0),
        radius: float = 0.2,
        density_ratio: float = 0.35,
        *,
        friction: float = 0.0,
        initial_vel=(0.0, 0.0, 0.0),
        initial_omega=(0.0, 0.0, 0.0),
    ) -> None:
        super().__init__(center=_Vec3(*center), radius=radius, density_ratio=density_ratio)
        self.friction = float(friction)
        self.initial_vel = tuple(float(x) for x in initial_vel)
        self.initial_omega = tuple(float(x) for x in initial_omega)


@dataclass
class FluidMeshBody:
    """Closed manifold triangle mesh for 6-DOF rigid buoyancy & torque coupling."""

    vertices: np.ndarray
    triangles: np.ndarray
    density_ratio: float = 0.45
    friction: float = 0.08
    initial_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_omega: tuple[float, float, float] = (0.0, 0.0, 0.0)


class FluidBodyDesc(C.Structure):
    _fields_ = [
        ("shape_type", C.c_int),
        ("vert_offset", C.c_int),
        ("vert_count", C.c_int),
        ("tri_offset", C.c_int),
        ("tri_count", C.c_int),
        ("radius", C.c_float),
        ("density_ratio", C.c_float),
        ("friction", C.c_float),
        ("initial_pos", _Vec3),
        ("initial_vel", _Vec3),
        ("initial_omega", _Vec3),
    ]


class FluidBodyPose(C.Structure):
    _fields_ = [
        ("pos", _Vec3),
        ("rot", _Quat),
    ]


class FluidEmitterSample(C.Structure):
    _fields_ = [
        ("pos", _Vec3),
        ("vel", _Vec3),
        ("frame_start", C.c_int),
        ("frame_end", C.c_int),
    ]

    def __init__(
        self,
        pos=(0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        frame_start: int = 0,
        frame_end: int = 2_000_000_000,
    ) -> None:
        super().__init__(
            pos=_Vec3(*pos),
            vel=_Vec3(*vel),
            frame_start=int(frame_start),
            frame_end=int(frame_end),
        )


class FluidOutflow(C.Structure):
    _fields_ = [
        ("center", _Vec3),
        ("inv_basis", _Mat3),
        ("frame_start", C.c_int),
        ("frame_end", C.c_int),
    ]

    def __init__(
        self,
        center=(0.0, 0.0, 0.0),
        inv_basis=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        frame_start: int = -2_000_000_000,
        frame_end: int = 2_000_000_000,
    ) -> None:
        super().__init__(
            center=_Vec3(*center),
            inv_basis=_Mat3(*inv_basis),
            frame_start=int(frame_start),
            frame_end=int(frame_end),
        )


def fluid_library_path() -> Path | None:
    if sys.platform == "win32":
        name = "gpu_xpbd_fluid.dll"
    elif sys.platform == "darwin":
        name = "libgpu_xpbd_fluid.dylib"
    elif sys.platform.startswith("linux"):
        name = "libgpu_xpbd_fluid.so"
    else:
        return None
    return Path(__file__).resolve().parents[1] / "bin" / name


@cache
def _load_fluid_library() -> C.CDLL:
    path = fluid_library_path()
    if path is None or not path.is_file():
        raise RuntimeError(f"{FLUID_BACKEND_NAME} liquid module is not available for this installation")
    lib = C.CDLL(str(path))
    incompatible = f"Incompatible {FLUID_BACKEND_NAME} liquid module; rebuild with python build.py --fluid-only"
    abi_version = getattr(lib, "gpuxpbd_fluid_abi_version", None)
    if abi_version is None:
        raise RuntimeError(incompatible)
    abi_version.restype, abi_version.argtypes = C.c_int, []
    if abi_version() != FLUID_ABI_VERSION:
        raise RuntimeError(incompatible)

    signatures = (
        ("sizeof_params", C.c_int, []),
        ("sizeof_body_desc", C.c_int, []),
        ("sizeof_body_pose", C.c_int, []),
        ("sizeof_emitter_sample", C.c_int, []),
        ("sizeof_outflow", C.c_int, []),
        ("max_particles", C.c_int, []),
        ("last_error", C.c_char_p, []),
        ("available", C.c_int, []),
        (
            "create",
            C.c_void_p,
            [
                C.c_int,
                C.c_int,
                _FloatPtr,
                C.POINTER(FluidParams),
                C.c_int,
                _FloatPtr,
                C.c_int,
                _IntPtr,
                C.c_int,
                C.POINTER(FluidBodyDesc),
                _FloatPtr,
                C.c_int,
                _IntPtr,
                C.c_int,
                C.c_int,
                C.POINTER(FluidEmitterSample),
                C.c_int,
                C.POINTER(FluidOutflow),
                C.POINTER(FluidBodyPose),
            ],
        ),
        (
            "step",
            C.c_int,
            [C.c_void_p, C.c_int, C.c_int, _FloatPtr, C.POINTER(FluidBodyPose), _IntPtr],
        ),
        ("destroy", None, [C.c_void_p]),
    )
    for name, restype, argtypes in signatures:
        fn = getattr(lib, f"gpuxpbd_fluid_{name}", None)
        if fn is None:
            raise RuntimeError(f"Invalid {FLUID_BACKEND_NAME} liquid module: missing {name} export")
        fn.restype = restype
        fn.argtypes = argtypes

    for name, record, size in (
        ("params", FluidParams, 88),
        ("body_desc", FluidBodyDesc, 68),
        ("body_pose", FluidBodyPose, 28),
        ("emitter_sample", FluidEmitterSample, 32),
        ("outflow", FluidOutflow, 56),
    ):
        if C.sizeof(record) != size or getattr(lib, f"gpuxpbd_fluid_sizeof_{name}")() != size:
            raise RuntimeError(incompatible)
    if lib.gpuxpbd_fluid_max_particles() != FLUID_MAX_PARTICLES:
        raise RuntimeError(incompatible)
    return lib


def _native_error(lib: C.CDLL) -> RuntimeError:
    msg = lib.gpuxpbd_fluid_last_error()
    return RuntimeError(msg.decode("utf-8", errors="replace") if msg else f"{FLUID_BACKEND_NAME} liquid failed")


def require_cuda_liquid() -> None:
    """Require the platform's liquid backend; the historical name is part of the Python API."""
    lib = _load_fluid_library()
    if not lib.gpuxpbd_fluid_available():
        raise _native_error(lib)


class GpuFluidSolver:
    """GPU XPBD liquid session supporting static BVH obstacles, 6-DOF bodies, and inflow/outflow."""

    _handle = None

    def __init__(
        self,
        positions: np.ndarray | None,
        params: FluidParams,
        sphere: FluidSphere | None = None,
        *,
        capacity: int | None = None,
        obstacle_verts: np.ndarray | None = None,
        obstacle_tris: np.ndarray | None = None,
        bodies: Sequence[FluidSphere | FluidMeshBody] | None = None,
        emitters: Sequence[FluidEmitterSample] | None = None,
        outflows: Sequence[FluidOutflow] | None = None,
    ) -> None:
        if positions is None or len(positions) == 0:
            arr = np.empty((0, 3), dtype=np.float32)
        else:
            arr = np.ascontiguousarray(positions, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError("Liquid particle positions must have shape (N, 3)")
        self.initial_count = int(arr.shape[0])
        self.count = int(capacity if capacity is not None else self.initial_count)
        if not 1 <= self.count <= FLUID_MAX_PARTICLES or self.initial_count > self.count:
            raise ValueError(f"Expected 1 to {FLUID_MAX_PARTICLES} liquid particle capacity")
        if self.initial_count == 0 and not emitters:
            raise ValueError("Expected initial liquid particles or at least one inflow emitter")

        # Static obstacle mesh
        obs_v_ptr = None
        obs_t_ptr = None
        n_obs_v = 0
        n_obs_t = 0
        if obstacle_verts is not None and obstacle_tris is not None and len(obstacle_tris) > 0:
            obs_v = np.ascontiguousarray(obstacle_verts, dtype=np.float32)
            obs_t = np.ascontiguousarray(obstacle_tris, dtype=np.int32)
            if obs_v.ndim != 2 or obs_v.shape[1] != 3 or obs_t.ndim != 2 or obs_t.shape[1] != 3:
                raise ValueError("Static obstacle buffers must have shapes (V, 3) and (T, 3)")
            n_obs_v = int(obs_v.shape[0])
            n_obs_t = int(obs_t.shape[0])
            obs_v_ptr = obs_v.ctypes.data_as(_FloatPtr)
            obs_t_ptr = obs_t.ctypes.data_as(_IntPtr)

        # Dynamic rigid bodies (legacy single sphere + general list)
        body_list: list[FluidSphere | FluidMeshBody] = []
        if sphere is not None:
            body_list.append(sphere)
        if bodies is not None:
            body_list.extend(bodies)
        n_bodies = len(body_list)
        if n_bodies > FLUID_MAX_BODIES:
            raise ValueError(f"At most {FLUID_MAX_BODIES} rigid bodies are supported per liquid bake")

        desc_arr = (FluidBodyDesc * n_bodies)() if n_bodies > 0 else None
        pose_arr = (FluidBodyPose * n_bodies)() if n_bodies > 0 else None
        mesh_vert_chunks: list[np.ndarray] = []
        mesh_tri_chunks: list[np.ndarray] = []
        v_cursor = 0
        t_cursor = 0
        for idx, item in enumerate(body_list):
            if isinstance(item, FluidSphere):
                friction = float(getattr(item, "friction", 0.0))
                init_vel = getattr(item, "initial_vel", (0.0, 0.0, 0.0))
                init_omega = getattr(item, "initial_omega", (0.0, 0.0, 0.0))
                desc_arr[idx] = FluidBodyDesc(
                    FLUID_BODY_SPHERE,
                    0,
                    0,
                    0,
                    0,
                    float(item.radius),
                    float(item.density_ratio),
                    friction,
                    _Vec3(*item.center),
                    _Vec3(*init_vel),
                    _Vec3(*init_omega),
                )
            elif isinstance(item, FluidMeshBody):
                bv = np.ascontiguousarray(item.vertices, dtype=np.float32)
                bt = np.ascontiguousarray(item.triangles, dtype=np.int32)
                if bv.ndim != 2 or bv.shape[1] != 3 or bt.ndim != 2 or bt.shape[1] != 3:
                    raise ValueError("Rigid body mesh vertices/triangles must have shapes (V, 3) and (T, 3)")
                desc_arr[idx] = FluidBodyDesc(
                    FLUID_BODY_MESH,
                    v_cursor,
                    int(bv.shape[0]),
                    t_cursor,
                    int(bt.shape[0]),
                    0.0,
                    float(item.density_ratio),
                    float(item.friction),
                    _Vec3(0.0, 0.0, 0.0),
                    _Vec3(*item.initial_vel),
                    _Vec3(*item.initial_omega),
                )
                mesh_vert_chunks.append(bv)
                mesh_tri_chunks.append(bt)
                v_cursor += int(bv.shape[0])
                t_cursor += int(bt.shape[0])
            else:
                raise TypeError(f"Unsupported rigid body descriptor: {type(item)!r}")

        body_v_arr = np.concatenate(mesh_vert_chunks, axis=0) if mesh_vert_chunks else None
        body_t_arr = np.concatenate(mesh_tri_chunks, axis=0) if mesh_tri_chunks else None
        body_v_ptr = body_v_arr.ctypes.data_as(_FloatPtr) if body_v_arr is not None else None
        body_t_ptr = body_t_arr.ctypes.data_as(_IntPtr) if body_t_arr is not None else None

        # Emitters & Outflows
        n_emit = len(emitters) if emitters else 0
        emit_arr = (FluidEmitterSample * n_emit)(*emitters) if n_emit > 0 else None
        n_outflow = len(outflows) if outflows else 0
        outflow_arr = (FluidOutflow * n_outflow)(*outflows) if n_outflow > 0 else None

        self._poses = pose_arr
        self._num_bodies = n_bodies
        self._active_c = C.c_int(self.initial_count)
        self._frame_cursor = 0
        self._lib = _load_fluid_library()
        rest_ptr = arr.ctypes.data_as(_FloatPtr) if self.initial_count > 0 else None
        self._handle = self._lib.gpuxpbd_fluid_create(
            self.count,
            self.initial_count,
            rest_ptr,
            C.byref(params),
            n_obs_v,
            obs_v_ptr,
            n_obs_t,
            obs_t_ptr,
            n_bodies,
            desc_arr,
            body_v_ptr,
            v_cursor,
            body_t_ptr,
            t_cursor,
            n_emit,
            emit_arr,
            n_outflow,
            outflow_arr,
            pose_arr,
        )
        if not self._handle:
            raise _native_error(self._lib)
        self.initial_body_poses = self.body_poses

    @property
    def active_count(self) -> int:
        return int(self._active_c.value)

    @property
    def body_poses(self) -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
        """List of ((x, y, z), (qx, qy, qz, qw)) poses for all rigid bodies."""
        if self._poses is None:
            return []
        return [(tuple(p.pos), tuple(p.rot)) for p in self._poses]

    @property
    def sphere_center(self) -> tuple[float, float, float] | None:
        """First rigid body center after the last successful frame, in input coordinates."""
        if self._poses is None or self._num_bodies < 1:
            return None
        return tuple(self._poses[0].pos)

    def step(self, out: np.ndarray | None = None, *, frame_index: int | None = None) -> np.ndarray:
        if not self._handle:
            raise RuntimeError(f"{FLUID_BACKEND_NAME} liquid session is closed")
        if out is None:
            out = np.empty((self.count, 3), dtype=np.float32)
        if (
            out.shape != (self.count, 3)
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or not out.flags.aligned
        ):
            raise ValueError("Liquid output must be a writable contiguous float32 array of shape (N, 3)")
        f_idx = self._frame_cursor if frame_index is None else int(frame_index)
        self._frame_cursor = f_idx + 1
        if not self._lib.gpuxpbd_fluid_step(
            self._handle,
            f_idx,
            self.count,
            out.ctypes.data_as(_FloatPtr),
            self._poses,
            C.byref(self._active_c),
        ):
            raise _native_error(self._lib)
        return out

    def close(self) -> None:
        if self._handle:
            self._lib.gpuxpbd_fluid_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> GpuFluidSolver:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
