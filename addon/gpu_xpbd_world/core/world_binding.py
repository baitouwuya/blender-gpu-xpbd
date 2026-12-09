# SPDX-License-Identifier: GPL-2.0-or-later
"""Cross-platform ctypes binding for the Unified XPBD Multi-Physics World C ABI v1.0."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from .mac_adapter import configure_macos_compute_env, world_library_filename

XPBD_WORLD_ABI_VERSION = 10000

XPBD_CAP_SOFT_BODY = 1 << 0
XPBD_CAP_RIGID_JOINTS = 1 << 1
XPBD_CAP_CLOTH_PLASTICITY = 1 << 2
XPBD_CAP_CLOTH_TEARING = 1 << 3
XPBD_CAP_COSSERAT_HAIR = 1 << 4
XPBD_CAP_HAIR_COHESION = 1 << 5
XPBD_CAP_HAIR_REST_CHORDS = 1 << 6
XPBD_CAP_HAIR_WIND = 1 << 7

XPBD_STATUS_OK = 0
XPBD_STATUS_INVALID_ARGUMENT = -1
XPBD_STATUS_INVALID_HANDLE = -2
XPBD_STATUS_UNSUPPORTED_BACKEND = -3
XPBD_STATUS_BACKEND_FAILURE = -4
XPBD_STATUS_CAPACITY_FAILURE = -5
XPBD_STATUS_BUFFER_MAPPED = -6

XPBD_BACKEND_AUTO = 0
XPBD_BACKEND_METAL = 1
XPBD_BACKEND_CUDA = 2
XPBD_BACKEND_VULKAN = 3

XPBD_ENTITY_CLOTH = 1
XPBD_ENTITY_HAIR = 2
XPBD_ENTITY_FLUID_DOMAIN = 3
XPBD_ENTITY_RIGID_BODY = 4
XPBD_ENTITY_COLLIDER = 5
XPBD_ENTITY_SOFT_BODY = 100
XPBD_ENTITY_RIGID_JOINT = 101
XPBD_ENTITY_GRANULAR = 102

BACKEND_NAME_TO_ENUM = {
    "AUTO": XPBD_BACKEND_AUTO,
    "METAL": XPBD_BACKEND_METAL,
    "CUDA": XPBD_BACKEND_CUDA,
    "VULKAN": XPBD_BACKEND_VULKAN,
}
BACKEND_ENUM_TO_NAME = {v: k for k, v in BACKEND_NAME_TO_ENUM.items()}

XPBD_BUFFER_POS = 1
XPBD_BUFFER_PREV_POS = 2
XPBD_BUFFER_PRED_POS = 3
XPBD_BUFFER_VEL = 4
XPBD_BUFFER_EXT_FORCE = 5
XPBD_BUFFER_META = 6
XPBD_BUFFER_LAMBDA_DENSITY = 7
XPBD_BUFFER_PIN_TARGET = 8
XPBD_BUFFER_RIGID_STATE = 9
XPBD_BUFFER_RENDER_POS = 10
XPBD_BUFFER_RESIDUAL_ERROR = 11
XPBD_BUFFER_ACTIVE = 12
XPBD_BUFFER_WETNESS = 13
XPBD_BUFFER_BROKEN_CONSTRAINTS = 14
XPBD_BUFFER_RENDER_TRIANGLES = 15
XPBD_BUFFER_RENDER_TO_SIM = 16
XPBD_BUFFER_ROD_ORIENTATIONS = 17
XPBD_BUFFER_TOPOLOGY_EVENTS = 18
XPBD_BUFFER_JOINT_STATE = 19

XPBD_FORCE_GRAVITY = 1
XPBD_FORCE_DIRECTIONAL = 2
XPBD_FORCE_POINT = 3
XPBD_FORCE_VORTEX = 4
XPBD_FORCE_HARMONIC = 5
XPBD_FORCE_TURBULENCE = 6
XPBD_FORCE_HAIR_WIND = 7

XPBD_COLLIDER_MESH = 1
XPBD_COLLIDER_SPHERE = 2
XPBD_COLLIDER_BOX = 3
XPBD_COLLIDER_CAPSULE = 4

XPBD_RIGID_SHAPE_SPHERE = 0
XPBD_RIGID_SHAPE_MESH = 1

XPBD_PHASE_CLOTH = 1 << 0
XPBD_PHASE_HAIR = 1 << 1
XPBD_PHASE_FLUID = 1 << 2
XPBD_PHASE_SOFT_BODY = 1 << 3
XPBD_PHASE_GRANULAR = 1 << 4
XPBD_PARTICLE_ACTIVE = 1 << 8
XPBD_PARTICLE_PINNED = 1 << 9
XPBD_FORCE_MASK_CLOTH = XPBD_PHASE_CLOTH
XPBD_FORCE_MASK_HAIR = XPBD_PHASE_HAIR
XPBD_FORCE_MASK_FLUID = XPBD_PHASE_FLUID
XPBD_FORCE_MASK_RIGID = 1 << 5
XPBD_FORCE_MASK_ALL = 0xFFFFFFFF

XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION = 1 << 0
XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION = 1 << 1
XPBD_CLOTH_FLAG_ENABLE_GROUND = 1 << 2
XPBD_CLOTH_FLAG_ENABLE_PRESSURE = 1 << 3
XPBD_CLOTH_FLAG_ENABLE_TETHER = 1 << 4
XPBD_CLOTH_FLAG_HARD_PINS = 1 << 5

XPBD_HAIR_FLAG_ENABLE_SELF_COLLISION = 1 << 0
XPBD_HAIR_FLAG_ENABLE_BODY_COLLISION = 1 << 1
XPBD_HAIR_FLAG_ENABLE_GROUND = 1 << 2
XPBD_HAIR_FLAG_ENABLE_TETHER = 1 << 3
XPBD_HAIR_FLAG_COMPLIANT_PINS = 1 << 4
XPBD_HAIR_FLAG_AUTHORED_REST = 1 << 6
XPBD_HAIR_FLAG_REST_CHORDS = 1 << 7

XPBD_COLLIDER_FLAG_STATIC = 1 << 0
XPBD_COLLIDER_FLAG_RIGID = 1 << 1
XPBD_COLLIDER_FLAG_THIN_SHELL = 1 << 2

XPBD_RIGID_FLAG_DYNAMIC = 0
XPBD_RIGID_FLAG_KINEMATIC = 1 << 0

XPBD_COUPLING_ENABLE_FLUID_CLOTH = 1 << 0
XPBD_COUPLING_ENABLE_FLUID_HAIR = 1 << 1
XPBD_COUPLING_ENABLE_CLOTH_RIGID = 1 << 2
XPBD_COUPLING_ENABLE_HAIR_RIGID = 1 << 3
XPBD_COUPLING_ENABLE_FLUID_SOFT_BODY = 1 << 4
XPBD_COUPLING_ENABLE_SOFT_BODY_RIGID = 1 << 5

XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION = 1 << 0
XPBD_SOFT_BODY_FLAG_ENABLE_GROUND = 1 << 1
XPBD_SOFT_BODY_FLAG_ENABLE_PINS = 1 << 2
XPBD_SOFT_BODY_FLAG_ENABLE_FLUID_COUPLING = 1 << 3
XPBD_SOFT_BODY_FLAG_ENABLE_RIGID_COUPLING = 1 << 4
XPBD_SOFT_BODY_FLAG_USE_LAME = 1 << 5

XPBD_CLOTH_PHASE3_FLAG_ENABLE_PLASTICITY = 1 << 0
XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING = 1 << 1
XPBD_CLOTH_PHASE3_FLAG_ENABLE_TOPOLOGY_SPLIT = 1 << 2

XPBD_HAIR_COSSERAT_FLAG_ENABLE = 1 << 0
XPBD_HAIR_COSSERAT_FLAG_USE_INITIAL_ORIENTATIONS = 1 << 1
XPBD_HAIR_COSSERAT_FLAG_USE_REST_DARBOUX = 1 << 2

XPBD_RIGID_JOINT_FIXED = 0
XPBD_RIGID_JOINT_BALL = 1
XPBD_RIGID_JOINT_HINGE = 2
XPBD_RIGID_JOINT_SLIDER = 3
XPBD_RIGID_JOINT_DISTANCE = 4
XPBD_RIGID_JOINT_GENERIC_6DOF = 5

XPBD_JOINT_LIMIT_FREE = 0
XPBD_JOINT_LIMIT_LIMITED = 1
XPBD_JOINT_LIMIT_LOCKED = 2
XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR = 1 << 0
XPBD_RIGID_JOINT_FLAG_BREAKABLE = 1 << 1

XPBD_TOPOLOGY_EVENT_NONE = 0
XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN = 1
XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT = 2

XPBD_STEP_FLAG_NONE = 0
XPBD_STEP_FLAG_PROBE_OVERRIDE = 1 << 0
XPBD_STEP_FLAG_RHI_DIAGNOSTIC = 1 << 1


class XpbdWorldDesc(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32),
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("flags", C.c_uint32),
        ("initial_particle_capacity", C.c_uint32),
        ("initial_rigid_capacity", C.c_uint32),
        ("initial_constraint_capacity", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("gravity", C.c_float * 3),
        ("fixed_dt", C.c_float),
    ]


class XpbdClothDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("vertex_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("inverse_masses", C.POINTER(C.c_float)),
        ("render_vertex_count", C.c_uint32),
        ("triangle_count", C.c_uint32),
        ("triangle_indices", C.POINTER(C.c_uint32)),
        ("sewing_edge_count", C.c_uint32),
        ("sewing_edge_indices", C.POINTER(C.c_uint32)),
        ("pin_weights", C.POINTER(C.c_float)),
        ("stretch_weights", C.POINTER(C.c_float)),
        ("bend_weights", C.POINTER(C.c_float)),
        ("friction_weights", C.POINTER(C.c_float)),
        ("thickness_weights", C.POINTER(C.c_float)),
        ("mass_weights", C.POINTER(C.c_float)),
        ("shrink_weights", C.POINTER(C.c_float)),
        ("weld_tolerance", C.c_float),
        ("stretch_compliance", C.c_float),
        ("bend_compliance", C.c_float),
        ("sew_compliance", C.c_float),
        ("pin_compliance", C.c_float),
        ("constraint_damping", C.c_float),
        ("thickness", C.c_float),
        ("friction", C.c_float),
        ("tether_max_scale", C.c_float),
        ("tether_stiffness", C.c_float),
        ("volume_compliance", C.c_float),
        ("volume_scale", C.c_float),
        ("pressure", C.c_float),
        ("air_drag", C.c_float),
        ("air_lift", C.c_float),
    ]


class XpbdHairCohesion(C.Structure):
    _fields_ = [("first", C.c_uint32), ("second", C.c_uint32), ("compliance", C.c_float), ("slack", C.c_float)]


HAIR_COHESION_DTYPE = np.dtype([("first", "<u4"), ("second", "<u4"), ("compliance", "<f4"), ("slack", "<f4")])


class XpbdHairDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("point_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("inverse_masses", C.POINTER(C.c_float)),
        ("strand_count", C.c_uint32),
        ("strand_offsets", C.POINTER(C.c_uint32)),
        ("segment_count", C.c_uint32),
        ("segment_indices", C.POINTER(C.c_uint32)),
        ("radii", C.POINTER(C.c_float)),
        ("pin_weights", C.POINTER(C.c_float)),
        ("root_stiffness", C.c_float),
        ("shape_retention", C.c_float),
        ("tip_taper", C.c_float),
        ("self_collision_radius", C.c_float),
        ("friction", C.c_float),
        ("thickness", C.c_float),
        ("constraint_damping", C.c_float),
        ("tether_max_scale", C.c_float),
        ("tether_stiffness", C.c_float),
        ("air_drag", C.c_float),
        ("air_lift", C.c_float),
        ("reserved0", C.c_uint32),
        ("linear_damping", C.c_float),
        ("reserved1", C.c_uint32),
        ("cohesion_count", C.c_uint32),
        ("reserved2", C.c_uint32),
        ("cohesion", C.POINTER(XpbdHairCohesion)),
    ]


class XpbdFluidEmitterSample(C.Structure):
    _fields_ = [
        ("position", C.c_float * 3),
        ("velocity", C.c_float * 3),
        ("frame_start", C.c_int32),
        ("frame_end", C.c_int32),
    ]


class XpbdFluidOutflow(C.Structure):
    _fields_ = [
        ("center", C.c_float * 3),
        ("inverse_basis", C.c_float * 9),
        ("frame_start", C.c_int32),
        ("frame_end", C.c_int32),
    ]


# Tagged XpbdFluidDesc.flags holds the initial live count when particle_count
# reserves an explicit range. Untagged descriptors retain ABI v10000 behavior.
_FLUID_EXPLICIT_SLOTS = 1 << 31


class XpbdFluidDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("particle_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("particle_radius", C.c_float),
        ("rest_density", C.c_float),
        ("compliance", C.c_float),
        ("viscosity", C.c_float),
        ("vorticity", C.c_float),
        ("pair_separation", C.c_float),
        ("xsph_blend", C.c_float),
        ("surface_tension", C.c_float),
        ("obstacle_margin", C.c_float),
        ("obstacle_friction", C.c_float),
        ("domain_lower", C.c_float * 3),
        ("domain_upper", C.c_float * 3),
        ("initial_velocity", C.c_float * 3),
        ("emitter_count", C.c_uint32),
        ("emitters", C.POINTER(XpbdFluidEmitterSample)),
        ("outflow_count", C.c_uint32),
        ("outflows", C.POINTER(XpbdFluidOutflow)),
    ]


class XpbdRigidBodyDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("position", C.c_float * 3),
        ("orientation_xyzw", C.c_float * 4),
        ("linear_velocity", C.c_float * 3),
        ("angular_velocity", C.c_float * 3),
        ("inverse_mass", C.c_float),
        ("inverse_inertia_body", C.c_float * 9),
        ("shape_type", C.c_int32),
        ("vertex_count", C.c_uint32),
        ("vertices_xyz", C.POINTER(C.c_float)),
        ("triangle_count", C.c_uint32),
        ("triangle_indices", C.POINTER(C.c_uint32)),
        ("radius", C.c_float),
        ("density", C.c_float),
        ("friction", C.c_float),
    ]


class XpbdRigidBodyGpuState(C.Structure):
    _fields_ = [
        ("com_inv_mass", C.c_float * 4),
        ("rot_xyzw", C.c_float * 4),
        ("vel_flags", C.c_float * 4),
        ("omega_shape", C.c_float * 4),
        ("pred_com_sdf_off", C.c_float * 4),
        ("pred_rot_xyzw", C.c_float * 4),
        ("shape_params", C.c_float * 4),
        ("sdf_origin", C.c_float * 4),
        ("inertia_body", C.c_float * 9),
        ("inv_inertia_body", C.c_float * 9),
        ("entity_id", C.c_uint32),
        ("sdf_count", C.c_uint32),
        ("hull_offset", C.c_uint32),
        ("hull_count", C.c_uint32),
        ("sdf_nx", C.c_uint32),
        ("sdf_ny", C.c_uint32),
        ("sdf_nz", C.c_uint32),
        ("shape_type", C.c_uint32),
        ("_pad_tail", C.c_uint32 * 2),
    ]


class XpbdColliderDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("type", C.c_uint32),
        ("flags", C.c_uint32),
        ("vertex_count", C.c_uint32),
        ("vertices_xyz", C.POINTER(C.c_float)),
        ("position", C.c_float * 3),
        ("radius", C.c_float),
        ("triangle_count", C.c_uint32),
        ("triangle_indices", C.POINTER(C.c_uint32)),
        ("margin", C.c_float),
        ("friction", C.c_float),
    ]


class XpbdForceField(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("type", C.c_uint32),
        ("flags", C.c_uint32),
        ("position", C.c_float * 3),
        ("direction", C.c_float * 3),
        ("strength", C.c_float),
        ("radius", C.c_float),
        ("frequency", C.c_float),
        ("phase", C.c_float),
    ]


def append_wind_field(
    fields: list[XpbdForceField], field: XpbdForceField, *, include_hair: bool, hair_specific_drag: float = 0.45,
) -> None:
    """Route Blender wind to the 0.x mass-specific hair law and the existing force law."""
    mask = field.flags or XPBD_FORCE_MASK_ALL  # Native ABI treats zero as all phases.
    if not include_hair or not mask & XPBD_FORCE_MASK_HAIR:
        fields.append(field)
        return
    if hair_specific_drag != 0.0:
        hair = XpbdForceField.from_buffer_copy(field)
        hair.type = XPBD_FORCE_HAIR_WIND
        hair.flags = XPBD_FORCE_MASK_HAIR
        hair.strength = hair_specific_drag
        fields.append(hair)
    non_hair = mask & ~XPBD_FORCE_MASK_HAIR
    if non_hair:
        other = XpbdForceField.from_buffer_copy(field)
        other.flags = non_hair
        fields.append(other)


class XpbdCouplingConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("compliance", C.c_float),
        ("damping", C.c_float),
        ("max_position_correction", C.c_float),
        ("wetness_mass_gain", C.c_float),
        ("fluid_cloth_compliance", C.c_float),
        ("fluid_cloth_drag", C.c_float),
        ("fluid_buoyancy", C.c_float),
        ("wetness_accumulation_rate", C.c_float),
        ("wetness_mass_multiplier", C.c_float),
        ("max_effective_mass_ratio", C.c_float),
        ("cloth_rigid_compliance", C.c_float),
        ("cloth_rigid_friction", C.c_float),
        ("max_rigid_mass_ratio", C.c_float),
    ]


class XpbdStepParams(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("dt", C.c_float),
        ("substeps", C.c_uint32),
        ("solver_iterations", C.c_uint32),
        ("self_collision_interval", C.c_uint32),
    ]


class XpbdStepStats(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("frame_index", C.c_uint32),
        ("substeps", C.c_uint32),
        ("particle_count", C.c_uint32),
        ("rigid_body_count", C.c_uint32),
        ("hot_kernel_override_active", C.c_uint32),
        ("max_position_delta", C.c_float),
        ("rigid_accumulator", C.c_float * 6),
    ]


class XpbdMappedView(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("byte_size", C.c_size_t),
        ("stride", C.c_uint32),
        ("entity_id", C.c_uint32),
        ("semantic", C.c_int32),
        ("token", C.c_uint32),
    ]


class XpbdWorldInfo(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("particle_count", C.c_uint32),
        ("particle_capacity", C.c_uint32),
        ("rigid_body_count", C.c_uint32),
        ("rigid_body_capacity", C.c_uint32),
        ("constraint_capacity", C.c_uint32),
        ("active_mappings", C.c_uint32),
        ("hot_kernel_override_active", C.c_uint32),
        ("binary_archive_hit", C.c_uint32),
        ("binary_archive_bypassed", C.c_uint32),
        ("uma_zero_copy", C.c_uint32),
        ("shader_content_hash", C.c_uint64),
        ("device_name", C.c_char * 128),
        ("archive_path", C.c_char * 256),
    ]


class XpbdSoftBodyDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("vertex_count", C.c_uint32),
        ("tet_count", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("inverse_masses", C.POINTER(C.c_float)),
        ("tet_indices", C.POINTER(C.c_uint32)),
        ("surface_triangle_count", C.c_uint32),
        ("surface_triangles", C.POINTER(C.c_uint32)),
        ("pin_weights", C.POINTER(C.c_float)),
        ("material_id", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("young_modulus", C.c_float),
        ("poisson_ratio", C.c_float),
        ("lame_lambda", C.c_float),
        ("lame_mu", C.c_float),
        ("hydrostatic_compliance", C.c_float),
        ("deviatoric_compliance", C.c_float),
        ("volume_scale", C.c_float),
        ("damping", C.c_float),
        ("friction", C.c_float),
        ("thickness", C.c_float),
        ("reserved1", C.c_uint32 * 2),
    ]


class XpbdRigidJointDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("type", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("body_a", C.c_uint32),
        ("body_b", C.c_uint32),
        ("local_anchor_a", C.c_float * 3),
        ("local_anchor_b", C.c_float * 3),
        ("local_frame_a_xyzw", C.c_float * 4),
        ("local_frame_b_xyzw", C.c_float * 4),
        ("linear_limit_mode", C.c_uint32 * 3),
        ("angular_limit_mode", C.c_uint32 * 3),
        ("linear_lower", C.c_float * 3),
        ("linear_upper", C.c_float * 3),
        ("angular_lower", C.c_float * 3),
        ("angular_upper", C.c_float * 3),
        ("compliance", C.c_float * 6),
        ("damping", C.c_float * 6),
        ("drive_target", C.c_float * 6),
        ("drive_velocity", C.c_float * 6),
        ("drive_stiffness", C.c_float * 6),
        ("break_force", C.c_float),
        ("break_torque", C.c_float),
        ("reserved1", C.c_uint32 * 2),
    ]


class XpbdRigidJointState(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("type", C.c_int32),
        ("broken", C.c_uint32),
        ("body_a", C.c_uint32),
        ("body_b", C.c_uint32),
        ("reserved0", C.c_uint32 * 2),
        ("applied_impulse", C.c_float * 6),
        ("stretch", C.c_float * 6),
        ("linear_error", C.c_float * 3),
        ("angular_error", C.c_float * 3),
        ("reserved1", C.c_float * 2),
    ]


class XpbdClothPhase3Config(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("stretch_yield_strain", C.c_float),
        ("stretch_plastic_rate", C.c_float),
        ("stretch_plastic_max", C.c_float),
        ("bend_yield_angle", C.c_float),
        ("bend_plastic_rate", C.c_float),
        ("bend_plastic_max", C.c_float),
        ("tear_stretch_threshold", C.c_float),
        ("tear_bend_threshold", C.c_float),
        ("max_tears_per_frame", C.c_uint32),
        ("enable_topology_split", C.c_uint32),
        ("reserved", C.c_uint32 * 2),
    ]


class XpbdHairCosseratConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("segment_count", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("stretch_shear_compliance", C.c_float),
        ("bend_compliance", C.c_float),
        ("twist_compliance", C.c_float),
        ("angular_damping", C.c_float),
        ("frame_inertia_scale", C.c_float),
        ("rest_twist_rate", C.c_float),
        ("initial_orientations_xyzw", C.POINTER(C.c_float)),
        ("rest_darboux_xyz", C.POINTER(C.c_float)),
        ("reserved1", C.c_uint32 * 2),
    ]


class XpbdTopologyEvent(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("type", C.c_int32),
        ("entity_id", C.c_uint32),
        ("constraint_index", C.c_uint32),
        ("topology_epoch", C.c_uint64),
        ("flags", C.c_uint32),
        ("vertex_a", C.c_uint32),
        ("vertex_b", C.c_uint32),
        ("reserved", C.c_uint32 * 2),
    ]


class XpbdTopologyInfo(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("entity_id", C.c_uint32),
        ("reserved_epoch", C.c_uint32),
        ("topology_epoch", C.c_uint64),
        ("pending_event_count", C.c_uint32),
        ("broken_constraint_count", C.c_uint32),
        ("render_vertex_count", C.c_uint32),
        ("triangle_count", C.c_uint32),
        ("split_vertex_count", C.c_uint32),
        ("reserved", C.c_uint32 * 3),
    ]


assert C.sizeof(XpbdWorldDesc) == 48
assert C.sizeof(XpbdClothDesc) == 192
assert XpbdHairDesc.reserved0.offset == 132
assert XpbdHairDesc.linear_damping.offset == 136
assert C.sizeof(XpbdHairCohesion) == HAIR_COHESION_DTYPE.itemsize == 16
assert XpbdHairCohesion.compliance.offset == 8 and XpbdHairCohesion.slack.offset == 12
assert XpbdHairDesc.cohesion_count.offset == 144 and XpbdHairDesc.cohesion.offset == 152
assert C.sizeof(XpbdHairDesc) == 160
assert C.sizeof(XpbdFluidEmitterSample) == 32
assert C.sizeof(XpbdFluidOutflow) == 56
assert C.sizeof(XpbdFluidDesc) == 136
assert C.sizeof(XpbdRigidBodyDesc) == 152
assert C.sizeof(XpbdRigidBodyGpuState) == 240
assert C.sizeof(XpbdColliderDesc) == 64
assert C.sizeof(XpbdForceField) == 52
assert C.sizeof(XpbdCouplingConfig) == 60
assert C.sizeof(XpbdStepParams) == 24
assert C.sizeof(XpbdStepStats) == 56
assert C.sizeof(XpbdMappedView) == 32
assert C.sizeof(XpbdWorldInfo) == 440
assert C.sizeof(XpbdSoftBodyDesc) == 128
assert C.sizeof(XpbdRigidJointDesc) == 288
assert C.sizeof(XpbdRigidJointState) == 112
assert C.sizeof(XpbdClothPhase3Config) == 56
assert C.sizeof(XpbdHairCosseratConfig) == 64
assert C.sizeof(XpbdTopologyEvent) == 48
assert C.sizeof(XpbdTopologyInfo) == 56
assert XpbdRigidJointDesc.type.offset == 8
assert XpbdRigidJointDesc.body_a.offset == 16
assert XpbdRigidJointState.type.offset == 8
assert XpbdTopologyEvent.type.offset == 4
assert XpbdTopologyInfo.reserved_epoch.offset == 12
assert XpbdTopologyInfo.topology_epoch.offset == 16

REQUIRED_WORLD_EXPORTS = (
    "xpbd_world_abi_version",
    "xpbd_world_last_error",
    "xpbd_world_create",
    "xpbd_world_destroy",
    "xpbd_world_get_info",
    "xpbd_add_cloth",
    "xpbd_add_hair",
    "xpbd_add_fluid_domain",
    "xpbd_add_rigid_body",
    "xpbd_add_collider",
    "xpbd_remove_entity",
    "xpbd_update_collider_mesh",
    "xpbd_update_pins",
    "xpbd_set_force_fields",
    "xpbd_set_coupling_matrix",
    "xpbd_attach_particles_to_rigid",
    "xpbd_world_step",
    "xpbd_map_entity_buffer",
    "xpbd_unmap_entity_buffer",
)

PHASE3_WORLD_EXPORTS = (
    "xpbd_world_phase3_capabilities",
    "xpbd_add_soft_body",
    "xpbd_add_rigid_joint",
    "xpbd_update_rigid_joint",
    "xpbd_get_rigid_joint_state",
    "xpbd_configure_cloth_phase3",
    "xpbd_configure_hair_cosserat",
    "xpbd_get_entity_topology_info",
    "xpbd_copy_entity_topology",
    "xpbd_copy_entity_topology_events",
)

_CACHED_WORLD_LIB: Optional[C.CDLL] = None
_CACHED_WORLD_SUMMARY: dict[str, "XpbdWorldDeviceInfo"] = {}


@dataclass(frozen=True)
class XpbdWorldDeviceInfo:
    available: bool
    abi_version: int = 0
    backend: str = ""
    device_name: str = ""
    uma_zero_copy: bool = False
    hot_kernel_override_active: bool = False
    error: str = ""


def world_library_path() -> Path:
    return Path(__file__).resolve().parent.parent / "bin" / world_library_filename()


def load_world_library() -> C.CDLL:
    """Load the Unified XPBD World shared library and verify C ABI v1.0 (10000)."""
    global _CACHED_WORLD_LIB
    if _CACHED_WORLD_LIB is not None:
        return _CACHED_WORLD_LIB

    configure_macos_compute_env()
    lib_path = world_library_path()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Unified XPBD World native library not found: {lib_path}")

    lib = C.CDLL(str(lib_path))
    for sym in REQUIRED_WORLD_EXPORTS:
        if not hasattr(lib, sym):
            raise RuntimeError(f"{lib_path.name} missing required C ABI v1.0 symbol '{sym}'")

    lib.xpbd_world_abi_version.argtypes = []
    lib.xpbd_world_abi_version.restype = C.c_uint32
    actual_abi = int(lib.xpbd_world_abi_version())
    if actual_abi != XPBD_WORLD_ABI_VERSION:
        raise RuntimeError(
            f"{lib_path.name} ABI mismatch: got v{actual_abi}, expected v{XPBD_WORLD_ABI_VERSION}"
        )

    lib.xpbd_world_last_error.argtypes = []
    lib.xpbd_world_last_error.restype = C.c_char_p
    lib.xpbd_world_create.argtypes = [C.POINTER(XpbdWorldDesc)]
    lib.xpbd_world_create.restype = C.c_uint64
    lib.xpbd_world_destroy.argtypes = [C.c_uint64]
    lib.xpbd_world_destroy.restype = None
    lib.xpbd_world_get_info.argtypes = [C.c_uint64, C.POINTER(XpbdWorldInfo)]
    lib.xpbd_world_get_info.restype = C.c_int32

    lib.xpbd_add_cloth.argtypes = [C.c_uint64, C.POINTER(XpbdClothDesc)]
    lib.xpbd_add_cloth.restype = C.c_uint32
    lib.xpbd_add_hair.argtypes = [C.c_uint64, C.POINTER(XpbdHairDesc)]
    lib.xpbd_add_hair.restype = C.c_uint32
    lib.xpbd_add_fluid_domain.argtypes = [C.c_uint64, C.POINTER(XpbdFluidDesc)]
    lib.xpbd_add_fluid_domain.restype = C.c_uint32
    lib.xpbd_add_rigid_body.argtypes = [C.c_uint64, C.POINTER(XpbdRigidBodyDesc)]
    lib.xpbd_add_rigid_body.restype = C.c_uint32
    lib.xpbd_add_collider.argtypes = [C.c_uint64, C.POINTER(XpbdColliderDesc)]
    lib.xpbd_add_collider.restype = C.c_uint32
    lib.xpbd_remove_entity.argtypes = [C.c_uint64, C.c_uint32]
    lib.xpbd_remove_entity.restype = C.c_int32

    lib.xpbd_update_collider_mesh.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(C.c_float), C.c_uint32]
    lib.xpbd_update_collider_mesh.restype = C.c_int32
    lib.xpbd_update_pins.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(C.c_float), C.c_uint32]
    lib.xpbd_update_pins.restype = C.c_int32
    lib.xpbd_set_force_fields.argtypes = [C.c_uint64, C.POINTER(XpbdForceField), C.c_uint32]
    lib.xpbd_set_force_fields.restype = C.c_int32
    lib.xpbd_set_coupling_matrix.argtypes = [C.c_uint64, C.POINTER(XpbdCouplingConfig)]
    lib.xpbd_set_coupling_matrix.restype = C.c_int32
    lib.xpbd_attach_particles_to_rigid.argtypes = [
        C.c_uint64,
        C.c_uint32,
        C.c_uint32,
        C.POINTER(C.c_uint32),
        C.POINTER(C.c_float),
        C.c_uint32,
        C.c_float,
    ]
    lib.xpbd_attach_particles_to_rigid.restype = C.c_int32
    lib.xpbd_world_step.argtypes = [C.c_uint64, C.POINTER(XpbdStepParams), C.POINTER(XpbdStepStats)]
    lib.xpbd_world_step.restype = C.c_int32

    lib.xpbd_map_entity_buffer.argtypes = [C.c_uint64, C.c_uint32, C.c_int32, C.POINTER(XpbdMappedView)]
    lib.xpbd_map_entity_buffer.restype = C.c_int32
    lib.xpbd_unmap_entity_buffer.argtypes = [C.c_uint64, C.POINTER(XpbdMappedView)]
    lib.xpbd_unmap_entity_buffer.restype = None

    # Phase 3 exports are optional while loading a v1.0 binary. Batch 4
    # wires these symbols into native/core/world.cpp.
    if hasattr(lib, "xpbd_world_phase3_capabilities"):
        lib.xpbd_world_phase3_capabilities.argtypes = []
        lib.xpbd_world_phase3_capabilities.restype = C.c_uint32
    if hasattr(lib, "xpbd_add_soft_body"):
        lib.xpbd_add_soft_body.argtypes = [C.c_uint64, C.POINTER(XpbdSoftBodyDesc)]
        lib.xpbd_add_soft_body.restype = C.c_uint32
    if hasattr(lib, "xpbd_add_rigid_joint"):
        lib.xpbd_add_rigid_joint.argtypes = [C.c_uint64, C.POINTER(XpbdRigidJointDesc)]
        lib.xpbd_add_rigid_joint.restype = C.c_uint32
    if hasattr(lib, "xpbd_update_rigid_joint"):
        lib.xpbd_update_rigid_joint.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(XpbdRigidJointDesc)]
        lib.xpbd_update_rigid_joint.restype = C.c_int32
    if hasattr(lib, "xpbd_get_rigid_joint_state"):
        lib.xpbd_get_rigid_joint_state.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(XpbdRigidJointState)]
        lib.xpbd_get_rigid_joint_state.restype = C.c_int32
    if hasattr(lib, "xpbd_configure_cloth_phase3"):
        lib.xpbd_configure_cloth_phase3.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(XpbdClothPhase3Config)]
        lib.xpbd_configure_cloth_phase3.restype = C.c_int32
    if hasattr(lib, "xpbd_configure_hair_cosserat"):
        lib.xpbd_configure_hair_cosserat.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(XpbdHairCosseratConfig)]
        lib.xpbd_configure_hair_cosserat.restype = C.c_int32
    if hasattr(lib, "xpbd_get_entity_topology_info"):
        lib.xpbd_get_entity_topology_info.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(XpbdTopologyInfo)]
        lib.xpbd_get_entity_topology_info.restype = C.c_int32
    if hasattr(lib, "xpbd_copy_entity_topology"):
        lib.xpbd_copy_entity_topology.argtypes = [
            C.c_uint64, C.c_uint32, C.POINTER(C.c_uint32), C.c_uint32,
            C.POINTER(C.c_uint32), C.c_uint32,
        ]
        lib.xpbd_copy_entity_topology.restype = C.c_int32
    if hasattr(lib, "xpbd_copy_entity_topology_events"):
        lib.xpbd_copy_entity_topology_events.argtypes = [
            C.c_uint64, C.c_uint32, C.POINTER(XpbdTopologyEvent), C.c_uint32,
            C.POINTER(C.c_uint32),
        ]
        lib.xpbd_copy_entity_topology_events.restype = C.c_int32

    _CACHED_WORLD_LIB = lib
    return lib


def query_world_device(backend: str = "AUTO") -> XpbdWorldDeviceInfo:
    key = backend.upper()
    if key in _CACHED_WORLD_SUMMARY:
        return _CACHED_WORLD_SUMMARY[key]
    try:
        with XpbdWorldClient(backend=key, initial_particle_capacity=16, initial_rigid_capacity=4, initial_constraint_capacity=16) as client:
            info = client.get_info()
            res = XpbdWorldDeviceInfo(
                available=True,
                abi_version=XPBD_WORLD_ABI_VERSION,
                backend=BACKEND_ENUM_TO_NAME.get(int(info.backend), str(info.backend)),
                device_name=info.device_name.decode("utf-8", errors="replace"),
                uma_zero_copy=bool(info.uma_zero_copy),
                hot_kernel_override_active=bool(info.hot_kernel_override_active),
            )
    except Exception as exc:
        res = XpbdWorldDeviceInfo(available=False, error=str(exc))
    _CACHED_WORLD_SUMMARY[key] = res
    return res


def _as_f32(arr: Optional[np.ndarray], cols: Optional[int] = None) -> Optional[np.ndarray]:
    if arr is None:
        return None
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if cols is not None and out.ndim == 2 and out.shape[1] != cols:
        raise ValueError(f"Expected array with {cols} columns, got shape {out.shape}")
    return out


def _as_u32(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.ascontiguousarray(arr, dtype=np.uint32)


def _ptr_f32(arr: Optional[np.ndarray]):
    return arr.ctypes.data_as(C.POINTER(C.c_float)) if arr is not None and arr.size > 0 else None


def _ptr_u32(arr: Optional[np.ndarray]):
    return arr.ctypes.data_as(C.POINTER(C.c_uint32)) if arr is not None and arr.size > 0 else None


class XpbdWorldClient:
    """High-level RAII Python wrapper around Unified XPBD Multi-Physics World C ABI v1.0."""

    def __init__(
        self,
        backend: str | int = "AUTO",
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
        fixed_dt: float = 1.0 / 60.0,
        initial_particle_capacity: int = 1024,
        initial_rigid_capacity: int = 16,
        initial_constraint_capacity: int = 4096,
    ) -> None:
        self._lib = load_world_library()
        self._handle: int = 0
        self._active_views: list[XpbdMappedView] = []

        backend_code = BACKEND_NAME_TO_ENUM.get(backend.upper(), XPBD_BACKEND_AUTO) if isinstance(backend, str) else int(backend)
        desc = XpbdWorldDesc(
            abi_version=XPBD_WORLD_ABI_VERSION,
            struct_size=C.sizeof(XpbdWorldDesc),
            backend=backend_code,
            flags=0,
            initial_particle_capacity=max(0, int(initial_particle_capacity)),
            initial_rigid_capacity=max(0, int(initial_rigid_capacity)),
            initial_constraint_capacity=max(0, int(initial_constraint_capacity)),
            reserved0=0,
            gravity=(C.c_float * 3)(float(gravity[0]), float(gravity[1]), float(gravity[2])),
            fixed_dt=float(fixed_dt),
        )
        handle = int(self._lib.xpbd_world_create(C.byref(desc)))
        if handle == 0:
            raise RuntimeError(f"xpbd_world_create failed: {self.last_error()}")
        self._handle = handle

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def is_open(self) -> bool:
        return self._handle != 0

    def last_error(self) -> str:
        raw = self._lib.xpbd_world_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _require_open(self) -> int:
        if self._handle == 0:
            raise RuntimeError("XpbdWorldClient handle is closed")
        return self._handle

    def _check_status(self, rc: int, op: str) -> None:
        if rc != XPBD_STATUS_OK:
            raise RuntimeError(f"{op} failed (status={rc}): {self.last_error()}")

    def _phase3_function(self, name: str):
        fn = getattr(self._lib, name, None)
        if fn is None:
            raise RuntimeError(f"{name} is unavailable: the loaded native library predates the Phase 3 ABI surface")
        return fn

    def phase3_capabilities(self) -> int:
        fn = getattr(self._lib, "xpbd_world_phase3_capabilities", None)
        return int(fn()) if fn is not None else 0

    def get_info(self) -> XpbdWorldInfo:
        h = self._require_open()
        info = XpbdWorldInfo()
        info.struct_size = C.sizeof(XpbdWorldInfo)
        self._check_status(int(self._lib.xpbd_world_get_info(h, C.byref(info))), "xpbd_world_get_info")
        return info

    def add_cloth(
        self,
        positions_xyz: np.ndarray,
        triangles: Optional[np.ndarray] = None,
        *,
        velocities_xyz: Optional[np.ndarray] = None,
        inverse_masses: Optional[np.ndarray] = None,
        sewing_edges: Optional[np.ndarray] = None,
        pin_weights: Optional[np.ndarray] = None,
        stretch_weights: Optional[np.ndarray] = None,
        bend_weights: Optional[np.ndarray] = None,
        friction_weights: Optional[np.ndarray] = None,
        thickness_weights: Optional[np.ndarray] = None,
        mass_weights: Optional[np.ndarray] = None,
        shrink_weights: Optional[np.ndarray] = None,
        flags: int = 0,
        material_id: int = 0,
        weld_tolerance: float = 0.0,
        stretch_compliance: float = 1e-6,
        bend_compliance: float = 1e-3,
        sew_compliance: float = 1e-5,
        pin_compliance: float = 1e-5,
        constraint_damping: float = 0.05,
        thickness: float = 0.0035,
        friction: float = 0.25,
        tether_max_scale: float = 1.06,
        tether_stiffness: float = 0.85,
        volume_compliance: float = -1.0,
        volume_scale: float = 1.0,
        pressure: float = 0.0,
        air_drag: float = 0.0,
        air_lift: float = 0.0,
    ) -> int:
        h = self._require_open()
        pos = _as_f32(positions_xyz, 3)
        assert pos is not None and pos.ndim == 2
        vel = _as_f32(velocities_xyz, 3)
        im = _as_f32(inverse_masses)
        tris = _as_u32(triangles)
        sew = _as_u32(sewing_edges)
        pw = _as_f32(pin_weights)
        sw = _as_f32(stretch_weights)
        bw = _as_f32(bend_weights)
        fw = _as_f32(friction_weights)
        tw = _as_f32(thickness_weights)
        mw = _as_f32(mass_weights)
        shw = _as_f32(shrink_weights)

        desc = XpbdClothDesc()
        desc.struct_size = C.sizeof(XpbdClothDesc)
        desc.flags = int(flags)
        desc.vertex_count = int(pos.shape[0])
        desc.material_id = int(material_id)
        desc.positions_xyz = _ptr_f32(pos)
        desc.velocities_xyz = _ptr_f32(vel)
        desc.inverse_masses = _ptr_f32(im)
        desc.render_vertex_count = int(pos.shape[0])
        desc.triangle_count = int(tris.size // 3) if tris is not None else 0
        desc.triangle_indices = _ptr_u32(tris)
        desc.sewing_edge_count = int(sew.size // 2) if sew is not None else 0
        desc.sewing_edge_indices = _ptr_u32(sew)
        desc.pin_weights = _ptr_f32(pw)
        desc.stretch_weights = _ptr_f32(sw)
        desc.bend_weights = _ptr_f32(bw)
        desc.friction_weights = _ptr_f32(fw)
        desc.thickness_weights = _ptr_f32(tw)
        desc.mass_weights = _ptr_f32(mw)
        desc.shrink_weights = _ptr_f32(shw)
        desc.weld_tolerance = float(weld_tolerance)
        desc.stretch_compliance = float(stretch_compliance)
        desc.bend_compliance = float(bend_compliance)
        desc.sew_compliance = float(sew_compliance)
        desc.pin_compliance = float(pin_compliance)
        desc.constraint_damping = float(constraint_damping)
        desc.thickness = float(thickness)
        desc.friction = float(friction)
        desc.tether_max_scale = float(tether_max_scale)
        desc.tether_stiffness = float(tether_stiffness)
        desc.volume_compliance = float(volume_compliance)
        desc.volume_scale = float(volume_scale)
        desc.pressure = float(pressure)
        desc.air_drag = float(air_drag)
        desc.air_lift = float(air_lift)

        eid = int(self._lib.xpbd_add_cloth(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_cloth failed: {self.last_error()}")
        return eid

    def add_hair(
        self,
        positions_xyz: np.ndarray,
        strand_offsets: Optional[np.ndarray] = None,
        *,
        velocities_xyz: Optional[np.ndarray] = None,
        inverse_masses: Optional[np.ndarray] = None,
        segment_indices: Optional[np.ndarray] = None,
        radii: Optional[np.ndarray] = None,
        pin_weights: Optional[np.ndarray] = None,
        flags: int = 0,
        material_id: int = 1,
        root_stiffness: float = 0.8,
        shape_retention: float = 0.05,
        tip_taper: float = 0.5,
        self_collision_radius: float = 0.004,
        friction: float = 0.2,
        thickness: float = 0.004,
        constraint_damping: float = 0.1,
        tether_max_scale: float = 1.05,
        tether_stiffness: float = 0.5,
        air_drag: float = 0.0,
        air_lift: float = 0.0,
        linear_damping: float = 1.35,
        cohesion: Optional[np.ndarray] = None,
    ) -> int:
        h = self._require_open()
        pos = _as_f32(positions_xyz, 3)
        assert pos is not None and pos.ndim == 2
        vel = _as_f32(velocities_xyz, 3)
        im = _as_f32(inverse_masses)
        soff = _as_u32(strand_offsets)
        segs = _as_u32(segment_indices)
        rad = _as_f32(radii)
        pw = _as_f32(pin_weights)

        caps = self.phase3_capabilities()
        if flags & XPBD_HAIR_FLAG_REST_CHORDS and not caps & XPBD_CAP_HAIR_REST_CHORDS:
            raise RuntimeError("The native XPBD library must be rebuilt for hair rest chords.")
        has_cohesion_abi = bool(caps & XPBD_CAP_HAIR_COHESION)
        desc = XpbdHairDesc()
        desc.struct_size = C.sizeof(XpbdHairDesc) if has_cohesion_abi else XpbdHairDesc.cohesion_count.offset
        if cohesion is not None:
            if cohesion.dtype != HAIR_COHESION_DTYPE or cohesion.ndim != 1:
                raise ValueError("Hair cohesion requires a one-dimensional HAIR_COHESION_DTYPE array.")
            if cohesion.size:
                if not has_cohesion_abi:
                    raise RuntimeError("The native XPBD library must be rebuilt for hair cohesion.")
                links = np.ascontiguousarray(cohesion)
                if len(links) > min(8 * len(pos), np.iinfo(np.uint32).max):
                    raise ValueError("Too many hair cohesion links for this particle stream.")
                desc.cohesion_count = len(links)
                desc.cohesion = links.ctypes.data_as(C.POINTER(XpbdHairCohesion))
        desc.flags = int(flags)
        desc.point_count = int(pos.shape[0])
        desc.material_id = int(material_id)
        desc.positions_xyz = _ptr_f32(pos)
        desc.velocities_xyz = _ptr_f32(vel)
        desc.inverse_masses = _ptr_f32(im)
        desc.strand_count = int(soff.size - 1) if soff is not None and soff.size >= 2 else 0
        desc.strand_offsets = _ptr_u32(soff)
        desc.segment_count = int(segs.size // 2) if segs is not None else 0
        desc.segment_indices = _ptr_u32(segs)
        desc.radii = _ptr_f32(rad)
        desc.pin_weights = _ptr_f32(pw)
        desc.root_stiffness = float(root_stiffness)
        desc.shape_retention = float(shape_retention)
        desc.tip_taper = float(tip_taper)
        desc.self_collision_radius = float(self_collision_radius)
        desc.friction = float(friction)
        desc.thickness = float(thickness)
        desc.constraint_damping = float(constraint_damping)
        desc.tether_max_scale = float(tether_max_scale)
        desc.tether_stiffness = float(tether_stiffness)
        desc.air_drag = float(air_drag)
        desc.air_lift = float(air_lift)
        desc.linear_damping = max(0.0, float(linear_damping))

        eid = int(self._lib.xpbd_add_hair(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_hair failed: {self.last_error()}")
        return eid

    def add_soft_body(
        self,
        positions_xyz: np.ndarray,
        tet_indices: np.ndarray,
        *,
        velocities_xyz: Optional[np.ndarray] = None,
        inverse_masses: Optional[np.ndarray] = None,
        surface_triangles: Optional[np.ndarray] = None,
        pin_weights: Optional[np.ndarray] = None,
        flags: int = 0,
        material_id: int = 0,
        young_modulus: float = 0.0,
        poisson_ratio: float = 0.45,
        lame_lambda: float = 0.0,
        lame_mu: float = 0.0,
        hydrostatic_compliance: float = 1e-6,
        deviatoric_compliance: float = 1e-6,
        volume_scale: float = 1.0,
        damping: float = 0.05,
        friction: float = 0.25,
        thickness: float = 0.0035,
    ) -> int:
        h = self._require_open()
        fn = self._phase3_function("xpbd_add_soft_body")
        pos = _as_f32(positions_xyz, 3)
        vel = _as_f32(velocities_xyz, 3)
        inv = _as_f32(inverse_masses)
        tets = _as_u32(tet_indices)
        tris = _as_u32(surface_triangles)
        pins = _as_f32(pin_weights)
        assert pos is not None and tets is not None and pos.ndim == 2
        tets = np.ascontiguousarray(tets.reshape(-1), dtype=np.uint32)
        if tris is not None:
            tris = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)
        desc = XpbdSoftBodyDesc()
        desc.struct_size = C.sizeof(XpbdSoftBodyDesc)
        desc.flags = int(flags)
        desc.vertex_count = int(pos.shape[0])
        desc.tet_count = int(tets.size // 4)
        desc.positions_xyz = _ptr_f32(pos)
        desc.velocities_xyz = _ptr_f32(vel)
        desc.inverse_masses = _ptr_f32(inv)
        desc.tet_indices = _ptr_u32(tets)
        desc.surface_triangle_count = int(tris.size // 3) if tris is not None else 0
        desc.surface_triangles = _ptr_u32(tris)
        desc.pin_weights = _ptr_f32(pins)
        desc.material_id = int(material_id)
        desc.young_modulus = float(young_modulus)
        desc.poisson_ratio = float(poisson_ratio)
        desc.lame_lambda = float(lame_lambda)
        desc.lame_mu = float(lame_mu)
        desc.hydrostatic_compliance = float(hydrostatic_compliance)
        desc.deviatoric_compliance = float(deviatoric_compliance)
        desc.volume_scale = float(volume_scale)
        desc.damping = float(damping)
        desc.friction = float(friction)
        desc.thickness = float(thickness)
        eid = int(fn(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_soft_body failed: {self.last_error()}")
        return eid

    def add_rigid_joint(self, desc: XpbdRigidJointDesc) -> int:
        h = self._require_open()
        fn = self._phase3_function("xpbd_add_rigid_joint")
        desc.struct_size = C.sizeof(XpbdRigidJointDesc)
        eid = int(fn(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_rigid_joint failed: {self.last_error()}")
        return eid

    def update_rigid_joint(self, joint_id: int, desc: XpbdRigidJointDesc) -> None:
        h = self._require_open()
        fn = self._phase3_function("xpbd_update_rigid_joint")
        desc.struct_size = C.sizeof(XpbdRigidJointDesc)
        self._check_status(int(fn(h, int(joint_id), C.byref(desc))), "xpbd_update_rigid_joint")

    def read_rigid_joint_state(self, joint_id: int) -> XpbdRigidJointState:
        h = self._require_open()
        fn = self._phase3_function("xpbd_get_rigid_joint_state")
        state = XpbdRigidJointState()
        state.struct_size = C.sizeof(XpbdRigidJointState)
        self._check_status(int(fn(h, int(joint_id), C.byref(state))), "xpbd_get_rigid_joint_state")
        return state

    def configure_cloth_phase3(self, entity_id: int, cfg: XpbdClothPhase3Config) -> None:
        h = self._require_open()
        fn = self._phase3_function("xpbd_configure_cloth_phase3")
        cfg.struct_size = C.sizeof(XpbdClothPhase3Config)
        self._check_status(int(fn(h, int(entity_id), C.byref(cfg))), "xpbd_configure_cloth_phase3")

    def configure_hair_cosserat(self, entity_id: int, cfg: XpbdHairCosseratConfig) -> None:
        h = self._require_open()
        fn = self._phase3_function("xpbd_configure_hair_cosserat")
        cfg.struct_size = C.sizeof(XpbdHairCosseratConfig)
        self._check_status(int(fn(h, int(entity_id), C.byref(cfg))), "xpbd_configure_hair_cosserat")

    def get_entity_topology_info(self, entity_id: int) -> XpbdTopologyInfo:
        h = self._require_open()
        fn = self._phase3_function("xpbd_get_entity_topology_info")
        info = XpbdTopologyInfo()
        info.struct_size = C.sizeof(XpbdTopologyInfo)
        self._check_status(int(fn(h, int(entity_id), C.byref(info))), "xpbd_get_entity_topology_info")
        return info

    def copy_entity_topology(self, entity_id: int) -> tuple[np.ndarray, np.ndarray]:
        h = self._require_open()
        fn = self._phase3_function("xpbd_copy_entity_topology")
        info = self.get_entity_topology_info(entity_id)
        triangles = np.empty(int(info.triangle_count) * 3, dtype=np.uint32)
        render_to_sim = np.empty(int(info.render_vertex_count), dtype=np.uint32)
        self._check_status(
            int(fn(
                h,
                int(entity_id),
                _ptr_u32(triangles),
                int(info.triangle_count),
                _ptr_u32(render_to_sim),
                int(info.render_vertex_count),
            )),
            "xpbd_copy_entity_topology",
        )
        return triangles.reshape((-1, 3)), render_to_sim

    def copy_entity_topology_events(self, entity_id: int) -> list[XpbdTopologyEvent]:
        h = self._require_open()
        fn = self._phase3_function("xpbd_copy_entity_topology_events")
        info = self.get_entity_topology_info(entity_id)
        capacity = max(0, int(info.pending_event_count))
        events = (XpbdTopologyEvent * max(1, capacity))()
        out_count = C.c_uint32(0)
        self._check_status(
            int(fn(h, int(entity_id), events, capacity, C.byref(out_count))),
            "xpbd_copy_entity_topology_events",
        )
        return [events[i] for i in range(int(out_count.value))]

    def add_fluid_domain(
        self,
        positions_xyz: np.ndarray,
        *,
        velocities_xyz: Optional[np.ndarray] = None,
        particle_radius: float = 0.03,
        rest_density: float = 6.0,
        compliance: float = 1e-2,
        viscosity: float = 0.08,
        vorticity: float = 0.15,
        pair_separation: float = 0.03,
        xsph_blend: float = 0.08,
        surface_tension: float = 0.0,
        obstacle_margin: float = 0.0,
        obstacle_friction: float = 0.15,
        domain_lower: Sequence[float] = (-2.0, -2.0, 0.0),
        domain_upper: Sequence[float] = (2.0, 2.0, 4.0),
        initial_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        emitters: Optional[Sequence[XpbdFluidEmitterSample]] = None,
        outflows: Optional[Sequence[XpbdFluidOutflow]] = None,
        material_id: int = 2,
        flags: int = 0,
        capacity: Optional[int] = None,
    ) -> int:
        h = self._require_open()
        pos = _as_f32(positions_xyz, 3)
        if pos is None or pos.ndim != 2:
            raise ValueError("Fluid positions must have shape (N, 3)")
        vel = _as_f32(velocities_xyz, 3)
        seed_count = len(pos)
        if vel is not None and vel.shape != pos.shape:
            raise ValueError("Fluid positions and velocities must have the same shape")
        if capacity is None:
            if seed_count == 0:
                raise ValueError("Empty fluid sources require an explicit positive capacity")
        else:
            if not 0 < capacity < _FLUID_EXPLICIT_SLOTS or seed_count > capacity:
                raise ValueError("Fluid slot capacity must be positive and fit every initial particle")
            if flags:
                raise ValueError("Explicit fluid capacity owns the descriptor flags field")
            flags = _FLUID_EXPLICIT_SLOTS | seed_count
            if seed_count < capacity:
                temp = np.zeros((capacity, 3), dtype=np.float32)
                temp[:seed_count] = pos
                pos = temp
                if vel is not None:
                    temp = np.zeros_like(pos)
                    temp[:seed_count] = vel
                    vel = temp
        emitter_arr = (XpbdFluidEmitterSample * len(emitters))(*emitters) if emitters else None
        outflow_arr = (XpbdFluidOutflow * len(outflows))(*outflows) if outflows else None

        desc = XpbdFluidDesc()
        desc.struct_size = C.sizeof(XpbdFluidDesc)
        desc.flags = int(flags)
        desc.particle_count = int(pos.shape[0])
        desc.material_id = int(material_id)
        desc.positions_xyz = _ptr_f32(pos)
        desc.velocities_xyz = _ptr_f32(vel)
        desc.particle_radius = float(particle_radius)
        desc.rest_density = float(rest_density)
        desc.compliance = float(compliance)
        desc.viscosity = float(viscosity)
        desc.vorticity = float(vorticity)
        desc.pair_separation = float(pair_separation)
        desc.xsph_blend = float(xsph_blend)
        desc.surface_tension = float(surface_tension)
        desc.obstacle_margin = float(obstacle_margin)
        desc.obstacle_friction = float(obstacle_friction)
        desc.domain_lower[:] = (float(domain_lower[0]), float(domain_lower[1]), float(domain_lower[2]))
        desc.domain_upper[:] = (float(domain_upper[0]), float(domain_upper[1]), float(domain_upper[2]))
        desc.initial_velocity[:] = (float(initial_velocity[0]), float(initial_velocity[1]), float(initial_velocity[2]))
        desc.emitter_count = len(emitters) if emitters else 0
        desc.emitters = emitter_arr
        desc.outflow_count = len(outflows) if outflows else 0
        desc.outflows = outflow_arr

        eid = int(self._lib.xpbd_add_fluid_domain(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_fluid_domain failed: {self.last_error()}")
        if capacity is not None and seed_count < capacity:
            active = self.read_active(eid)
            if len(active) != capacity or np.any(active[seed_count:]):
                raise RuntimeError("The native library does not support explicit fluid slot ranges. Rebuild the world library.")
        return eid

    def add_rigid_body(
        self,
        *,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        orientation_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        shape_type: int = XPBD_RIGID_SHAPE_SPHERE,
        radius: float = 0.1,
        vertices_xyz: Optional[np.ndarray] = None,
        triangles: Optional[np.ndarray] = None,
        density: float = 2.0,
        friction: float = 0.25,
        flags: int = XPBD_RIGID_FLAG_DYNAMIC,
    ) -> int:
        h = self._require_open()
        verts = _as_f32(vertices_xyz, 3)
        tris = _as_u32(triangles)

        desc = XpbdRigidBodyDesc()
        desc.struct_size = C.sizeof(XpbdRigidBodyDesc)
        desc.flags = int(flags)
        desc.position[:] = (float(position[0]), float(position[1]), float(position[2]))
        desc.orientation_xyzw[:] = (
            float(orientation_xyzw[0]),
            float(orientation_xyzw[1]),
            float(orientation_xyzw[2]),
            float(orientation_xyzw[3]),
        )
        desc.linear_velocity[:] = (float(linear_velocity[0]), float(linear_velocity[1]), float(linear_velocity[2]))
        desc.angular_velocity[:] = (float(angular_velocity[0]), float(angular_velocity[1]), float(angular_velocity[2]))
        desc.inverse_mass = 1.0
        desc.inverse_inertia_body[:] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        desc.shape_type = int(shape_type)
        desc.vertex_count = int(verts.shape[0]) if verts is not None else 0
        desc.vertices_xyz = _ptr_f32(verts)
        desc.triangle_count = int(tris.size // 3) if tris is not None else 0
        desc.triangle_indices = _ptr_u32(tris)
        desc.radius = float(radius)
        desc.density = float(density)
        desc.friction = float(friction)

        eid = int(self._lib.xpbd_add_rigid_body(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_rigid_body failed: {self.last_error()}")
        return eid

    def add_collider(
        self,
        vertices_xyz: np.ndarray,
        triangles: np.ndarray,
        *,
        flags: int = 0,
        margin: float = 0.008,
        friction: float = 0.35,
    ) -> int:
        h = self._require_open()
        verts = _as_f32(vertices_xyz, 3)
        tris = _as_u32(triangles)
        assert verts is not None and tris is not None

        desc = XpbdColliderDesc()
        desc.struct_size = C.sizeof(XpbdColliderDesc)
        desc.type = XPBD_COLLIDER_MESH
        desc.flags = int(flags)
        desc.vertex_count = int(verts.shape[0])
        desc.vertices_xyz = _ptr_f32(verts)
        desc.triangle_count = int(tris.size // 3)
        desc.triangle_indices = _ptr_u32(tris)
        desc.margin = float(margin)
        desc.friction = float(friction)

        eid = int(self._lib.xpbd_add_collider(h, C.byref(desc)))
        if eid == 0:
            raise RuntimeError(f"xpbd_add_collider failed: {self.last_error()}")
        return eid

    def remove_entity(self, entity_id: int) -> None:
        h = self._require_open()
        self._check_status(int(self._lib.xpbd_remove_entity(h, int(entity_id))), "xpbd_remove_entity")

    def update_collider_mesh(self, collider_id: int, vertices_xyz: np.ndarray) -> None:
        h = self._require_open()
        verts = _as_f32(vertices_xyz, 3)
        assert verts is not None
        self._check_status(
            int(self._lib.xpbd_update_collider_mesh(h, int(collider_id), _ptr_f32(verts), int(verts.shape[0]))),
            "xpbd_update_collider_mesh",
        )

    def update_pins(self, entity_id: int, targets_xyzw: np.ndarray) -> None:
        h = self._require_open()
        arr = _as_f32(targets_xyzw, 4)
        assert arr is not None
        self._check_status(
            int(self._lib.xpbd_update_pins(h, int(entity_id), _ptr_f32(arr), int(arr.shape[0]))),
            "xpbd_update_pins",
        )

    def set_force_fields(self, fields: Sequence[XpbdForceField]) -> None:
        h = self._require_open()
        n = len(fields)
        if n == 0:
            self._check_status(int(self._lib.xpbd_set_force_fields(h, None, 0)), "xpbd_set_force_fields")
            return
        if any(f.type == XPBD_FORCE_HAIR_WIND for f in fields) and not self.phase3_capabilities() & XPBD_CAP_HAIR_WIND:
            raise RuntimeError("The native XPBD library must be rebuilt for stable hair wind.")
        arr = (XpbdForceField * n)(*fields)
        self._check_status(int(self._lib.xpbd_set_force_fields(h, arr, n)), "xpbd_set_force_fields")

    def set_coupling_matrix(self, cfg: XpbdCouplingConfig) -> None:
        h = self._require_open()
        cfg.struct_size = C.sizeof(XpbdCouplingConfig)
        self._check_status(int(self._lib.xpbd_set_coupling_matrix(h, C.byref(cfg))), "xpbd_set_coupling_matrix")

    def attach_particles_to_rigid(
        self,
        cloth_or_hair_entity: int,
        rigid_entity: int,
        particle_indices: np.ndarray,
        local_offsets_xyz: np.ndarray,
        compliance: float = 1e-6,
    ) -> None:
        h = self._require_open()
        idx = _as_u32(particle_indices)
        off = _as_f32(local_offsets_xyz, 3)
        assert idx is not None and off is not None
        count = int(idx.size)
        if count == 0:
            return
        self._check_status(
            int(
                self._lib.xpbd_attach_particles_to_rigid(
                    h,
                    int(cloth_or_hair_entity),
                    int(rigid_entity),
                    _ptr_u32(idx),
                    _ptr_f32(off),
                    count,
                    float(compliance),
                )
            ),
            "xpbd_attach_particles_to_rigid",
        )

    def step(
        self,
        dt: float = 1.0 / 60.0,
        substeps: int = 4,
        solver_iterations: int = 4,
        self_collision_interval: int = 1,
        flags: int = 0,
    ) -> XpbdStepStats:
        h = self._require_open()
        params = XpbdStepParams(
            struct_size=C.sizeof(XpbdStepParams),
            flags=int(flags),
            dt=float(dt),
            substeps=max(1, int(substeps)),
            solver_iterations=max(1, int(solver_iterations)),
            self_collision_interval=max(1, int(self_collision_interval)),
        )
        stats = XpbdStepStats()
        stats.struct_size = C.sizeof(XpbdStepStats)
        self._check_status(int(self._lib.xpbd_world_step(h, C.byref(params), C.byref(stats))), "xpbd_world_step")
        return stats

    @contextmanager
    def map_buffer(self, entity_id: int, semantic: int) -> Iterator[np.ndarray]:
        """Context-managed zero-copy/staging NumPy view with guaranteed unmap on exit."""
        h = self._require_open()
        view = XpbdMappedView()
        self._check_status(
            int(self._lib.xpbd_map_entity_buffer(h, int(entity_id), int(semantic), C.byref(view))),
            f"xpbd_map_entity_buffer(entity={entity_id}, sem={semantic})",
        )
        self._active_views.append(view)
        try:
            count = int(view.byte_size // view.stride) if view.stride else 0
            if semantic in (XPBD_BUFFER_POS, XPBD_BUFFER_PREV_POS, XPBD_BUFFER_PRED_POS, XPBD_BUFFER_VEL, XPBD_BUFFER_RENDER_POS, XPBD_BUFFER_PIN_TARGET):
                arr = np.ctypeslib.as_array(C.cast(view.data, C.POINTER(C.c_float)), shape=(count, 4))
            elif semantic in (XPBD_BUFFER_WETNESS, XPBD_BUFFER_RESIDUAL_ERROR, XPBD_BUFFER_LAMBDA_DENSITY):
                arr = np.ctypeslib.as_array(C.cast(view.data, C.POINTER(C.c_float)), shape=(count,))
            elif semantic == XPBD_BUFFER_ACTIVE:
                arr = np.ctypeslib.as_array(C.cast(view.data, C.POINTER(C.c_uint32)), shape=(count,))
            else:
                arr = np.ctypeslib.as_array(C.cast(view.data, C.POINTER(C.c_uint8)), shape=(int(view.byte_size),))
            yield arr
        finally:
            try:
                self._active_views.remove(view)
            except ValueError:
                pass
            if self._handle != 0 and view.token != 0:
                self._lib.xpbd_unmap_entity_buffer(self._handle, C.byref(view))

    def read_render_positions(self, entity_id: int) -> np.ndarray:
        with self.map_buffer(entity_id, XPBD_BUFFER_RENDER_POS) as view:
            return np.array(view[:, :3], dtype=np.float32, copy=True)

    def read_positions(self, entity_id: int, limit: Optional[int] = None) -> np.ndarray:
        with self.map_buffer(entity_id, XPBD_BUFFER_POS) as view:
            sliced = view[:limit, :3] if limit is not None else view[:, :3]
            return np.array(sliced, dtype=np.float32, copy=True)

    def read_wetness(self, entity_id: int) -> Optional[np.ndarray]:
        try:
            with self.map_buffer(entity_id, XPBD_BUFFER_WETNESS) as view:
                return np.array(view, dtype=np.float32, copy=True)
        except RuntimeError:
            return None

    def read_residual_error(self, entity_id: int) -> Optional[np.ndarray]:
        try:
            with self.map_buffer(entity_id, XPBD_BUFFER_RESIDUAL_ERROR) as view:
                return np.array(view, dtype=np.float32, copy=True)
        except RuntimeError:
            return None

    def read_active(self, entity_id: int) -> np.ndarray:
        with self.map_buffer(entity_id, XPBD_BUFFER_ACTIVE) as view:
            return np.array(view, dtype=np.uint32, copy=True)

    def read_rigid_state(self, entity_id: int) -> XpbdRigidBodyGpuState:
        h = self._require_open()
        view = XpbdMappedView()
        self._check_status(
            int(self._lib.xpbd_map_entity_buffer(h, int(entity_id), XPBD_BUFFER_RIGID_STATE, C.byref(view))),
            "xpbd_map_entity_buffer(RIGID_STATE)",
        )
        try:
            if view.byte_size < C.sizeof(XpbdRigidBodyGpuState):
                raise RuntimeError("Rigid body mapped view smaller than XpbdRigidBodyGpuState")
            out = XpbdRigidBodyGpuState()
            C.memmove(C.byref(out), view.data, C.sizeof(XpbdRigidBodyGpuState))
            return out
        finally:
            if view.token != 0:
                self._lib.xpbd_unmap_entity_buffer(h, C.byref(view))

    def close(self) -> None:
        if self._handle == 0:
            return
        h = self._handle
        for view in list(self._active_views):
            if view.token != 0:
                self._lib.xpbd_unmap_entity_buffer(h, C.byref(view))
        self._active_views.clear()
        self._handle = 0
        self._lib.xpbd_world_destroy(h)

    def __enter__(self) -> "XpbdWorldClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
