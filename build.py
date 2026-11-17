#!/usr/bin/env python3
"""
Cross-Platform Multi-Backend Build Script for CUDA + Vulkan (+ macOS Metal slot) XPBD Cloth Solver.
1. Compiles native/kernels.cu + shared_types.h via NVRTC into sm_89 SASS CUBIN + compute_80 PTX (when NVRTC present).
2. Compiles native/vk_shaders.glsl (26 compute shaders) via shaderc / glslc into Vulkan 1.1 SPIR-V (embedded_spirv.h).
   - Also provides macOS spirv-cross -> Metal Shading Language (.metal) translation hook.
3. Compiles modular C++20 host library into bin/gpu_xpbd.{dll,dylib,so} (Windows MSVC, macOS Clang, Linux GCC/Clang).
4. Packages a standard Blender 5.3+ extension zip archive.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE_DIR = ROOT / "native"
ADDON_DIR = ROOT / "addon" / "gpu_xpbd_cloth"
BIN_DIR = ADDON_DIR / "bin"
BUILD_TMP = ROOT / "build"

VULKAN_SHADER_KERNELS: list[tuple[str, str]] = [
    ("gather_pins", "KERNEL_GATHER_PINS"),
    ("interp_collider", "KERNEL_INTERP_COLLIDER"),
    ("build_coll_leaves", "KERNEL_BUILD_COLL_LEAVES"),
    ("norm_coll", "KERNEL_NORM_COLL"),
    ("refit_bvh_level", "KERNEL_REFIT_BVH_LEVEL"),
    ("init_cloth_side", "KERNEL_INIT_CLOTH_SIDE"),
    ("detect_contacts", "KERNEL_DETECT_CONTACTS"),
    ("aerodynamics", "KERNEL_AERODYNAMICS"),
    ("predict", "KERNEL_PREDICT"),
    ("solve_dist_gs", "KERNEL_SOLVE_DIST_GS"),
    ("solve_dist_jacobi", "KERNEL_SOLVE_DIST_JACOBI"),
    ("apply_jacobi", "KERNEL_APPLY_JACOBI"),
    ("solve_bend_gs", "KERNEL_SOLVE_BEND_GS"),
    ("solve_bend_jacobi", "KERNEL_SOLVE_BEND_JACOBI"),
    ("pins_tethers", "KERNEL_PINS_TETHERS"),
    ("sh_count", "KERNEL_SH_COUNT"),
    ("sh_scan_blocks", "KERNEL_SH_SCAN_BLOCKS"),
    ("sh_scan_top", "KERNEL_SH_SCAN_TOP"),
    ("sh_scan_add", "KERNEL_SH_SCAN_ADD"),
    ("sh_scatter", "KERNEL_SH_SCATTER"),
    ("sh_solve_sc", "KERNEL_SH_SOLVE_SC"),
    ("sh_solve_ee", "KERNEL_SH_SOLVE_EE"),
    ("sh_apply_sc", "KERNEL_SH_APPLY_SC"),
    ("solve_contacts", "KERNEL_SOLVE_CONTACTS"),
    ("update_vel", "KERNEL_UPDATE_VEL"),
    ("reduce_stretch", "KERNEL_REDUCE_STRETCH"),
    ("scatter_render", "KERNEL_SCATTER_RENDER"),
]

FALLBACK_NVRTC_PATHS = [
    Path(r"D:\Environments\AI\ocr-rapid\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll"),
    Path(r"D:\Environments\AI\Whisper\.venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll"),
    Path(r"D:\Environments\AI\Fast-FoundationStereo\Lib\site-packages\torch\lib\nvrtc64_120_0.dll"),
    Path(r"D:\Environments\AI\GVHMR\.venv\Lib\site-packages\torch\lib\nvrtc64_120_0.dll"),
]

FALLBACK_SHADERC_PATHS = [
    Path(r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.shared\shaderc_shared.dll"),
]

FALLBACK_VCVARS_PATHS = [
    Path(r"C:\Programs\Microsoft Visual Studio\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
]


def locate_nvrtc_dll() -> Path | None:
    candidates: list[Path] = []
    env_override = os.environ.get("GPUXPBD_NVRTC_DLL")
    if env_override:
        candidates.append(Path(env_override))

    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        cuda_root = os.environ.get(env_key)
        if cuda_root:
            candidates.extend(sorted(Path(cuda_root).glob("bin/nvrtc64_*.dll"), reverse=True))
            candidates.extend(sorted(Path(cuda_root).glob("lib64/libnvrtc.so*"), reverse=True))

    for lib_name in ("nvrtc64_120_0.dll", "libnvrtc.so"):
        which_hit = shutil.which(lib_name)
        if which_hit:
            candidates.append(Path(which_hit))

    try:
        import nvidia.cuda_nvrtc  # type: ignore[import-not-found]
        pkg_dir = Path(nvidia.cuda_nvrtc.__file__).resolve().parent
        candidates.extend(sorted((pkg_dir / "bin").glob("nvrtc64_*.dll"), reverse=True))
        candidates.extend(sorted((pkg_dir / "lib").glob("libnvrtc.so*"), reverse=True))
    except Exception:
        pass

    candidates.extend(FALLBACK_NVRTC_PATHS)
    for p in candidates:
        if p.is_file():
            return p
    return None


def _vulkan_sdk_roots() -> list[Path]:
    roots: list[Path] = []
    vk_sdk = os.environ.get("VULKAN_SDK")
    if vk_sdk:
        roots.append(Path(vk_sdk))
    if sys.platform == "darwin":
        sdk_home = Path.home() / "VulkanSDK"
        if sdk_home.is_dir():
            roots.extend(sorted(sdk_home.glob("*/macOS"), reverse=True))
    return roots


def locate_moltenvk_dylib() -> Path | None:
    if sys.platform != "darwin":
        return None
    candidates: list[Path] = []
    for sdk_root in _vulkan_sdk_roots():
        candidates.append(sdk_root / "lib" / "libMoltenVK.dylib")
    candidates.extend([
        Path("/opt/homebrew/lib/libMoltenVK.dylib"),
        Path("/usr/local/lib/libMoltenVK.dylib"),
    ])
    for p in candidates:
        if p.is_file():
            return p
    return None


def locate_spirv_cross_lib() -> Path | None:
    candidates: list[Path] = []
    env_override = os.environ.get("GPUXPBD_SPIRV_CROSS_LIB")
    if env_override:
        candidates.append(Path(env_override))
    for vk_root in _vulkan_sdk_roots():
        candidates.extend([
            vk_root / "Bin" / "spirv-cross-c-shared.dll",
            vk_root / "lib" / "libspirv-cross-c-shared.dylib",
            vk_root / "lib" / "libspirv-cross-c-shared.so",
        ])
    candidates.extend([
        Path("/opt/homebrew/lib/libspirv-cross-c-shared.dylib"),
        Path("/usr/local/lib/libspirv-cross-c-shared.dylib"),
    ])
    for p in candidates:
        if p.is_file():
            return p
    return None


def locate_shaderc_dll() -> Path | None:
    candidates: list[Path] = []
    env_override = os.environ.get("GPUXPBD_SHADERC_LIB")
    if env_override:
        candidates.append(Path(env_override))

    # Auto-detect shaderc bundled with Blender 5.x when invoked via Blender's bundled Python
    py_exe = Path(sys.executable).resolve()
    for parent in py_exe.parents:
        candidates.append(parent / "blender.shared" / "shaderc_shared.dll")
        candidates.append(parent / "lib" / "libshaderc_shared.dylib")
        candidates.append(parent / "lib" / "libshaderc_shared.so")

    for vk_root in _vulkan_sdk_roots():
        candidates.extend([
            vk_root / "Bin" / "shaderc_shared.dll",
            vk_root / "lib" / "libshaderc_shared.dylib",
            vk_root / "lib" / "libshaderc_shared.so",
        ])

    candidates.extend(FALLBACK_SHADERC_PATHS)
    for p in candidates:
        if p.is_file():
            return p
    return None


def locate_vcvars64() -> Path:
    candidates: list[Path] = []
    env_override = os.environ.get("GPUXPBD_VCVARS64")
    if env_override:
        candidates.append(Path(env_override))

    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        proc = subprocess.run(
            [
                str(vswhere), "-latest", "-products", "*",
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                candidates.append(Path(line.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")

    candidates.extend(FALLBACK_VCVARS_PATHS)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate vcvars64.bat. Checked vswhere.exe and {FALLBACK_VCVARS_PATHS}")


def nvrtc_compile(
    nvrtc_dll_path: Path,
    cu_source: bytes,
    headers: list[tuple[bytes, bytes]],
    arch_flag: bytes,
    want_cubin: bool,
) -> bytes:
    bin_dir = str(nvrtc_dll_path.parent)
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    nvrtc = ctypes.CDLL(str(nvrtc_dll_path))

    num_hdrs = len(headers)
    c_hdr_srcs = (ctypes.c_char_p * num_hdrs)(*(src for _name, src in headers)) if num_hdrs else None
    c_hdr_names = (ctypes.c_char_p * num_hdrs)(*(name for name, _src in headers)) if num_hdrs else None

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog),
        cu_source,
        b"kernels.cu",
        num_hdrs,
        c_hdr_srcs,
        c_hdr_names,
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

    opts = [arch_flag, b"--use_fast_math", b"-std=c++17"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)

    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_text = ""
    if log_sz.value > 1:
        log_buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_text = log_buf.value.decode("utf-8", errors="replace").strip()

    if rc != 0:
        raise RuntimeError(f"NVRTC compile ({arch_flag.decode()}) failed (rc={rc}):\n{log_text}")
    if log_text:
        print(f"[NVRTC {arch_flag.decode()} log]\n{log_text}")

    out_sz = ctypes.c_size_t()
    if want_cubin:
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(out_sz))
        buf = ctypes.create_string_buffer(out_sz.value)
        nvrtc.nvrtcGetCUBIN(prog, buf)
        data = buf.raw
    else:
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(out_sz))
        buf = ctypes.create_string_buffer(out_sz.value)
        nvrtc.nvrtcGetPTX(prog, buf)
        data = buf.raw
        if not data.endswith(b"\x00"):
            data += b"\x00"

    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return data


def compile_vulkan_spirv_all() -> dict[str, bytes]:
    glsl_body = (NATIVE_DIR / "vk_shaders.glsl").read_text(encoding="utf-8")
    shaderc_path = locate_shaderc_dll()
    results: dict[str, bytes] = {}

    if shaderc_path is not None:
        os.environ["PATH"] = str(shaderc_path.parent) + os.pathsep + os.environ.get("PATH", "")
        lib = ctypes.CDLL(str(shaderc_path))
        lib.shaderc_compiler_initialize.restype = ctypes.c_void_p
        lib.shaderc_compiler_release.argtypes = [ctypes.c_void_p]
        lib.shaderc_compile_options_initialize.restype = ctypes.c_void_p
        lib.shaderc_compile_options_release.argtypes = [ctypes.c_void_p]
        lib.shaderc_compile_options_set_optimization_level.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.shaderc_compile_options_set_target_env.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
        lib.shaderc_compile_into_spv.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
        ]
        lib.shaderc_compile_into_spv.restype = ctypes.c_void_p
        lib.shaderc_result_release.argtypes = [ctypes.c_void_p]
        lib.shaderc_result_get_compilation_status.argtypes = [ctypes.c_void_p]
        lib.shaderc_result_get_compilation_status.restype = ctypes.c_int
        lib.shaderc_result_get_error_message.argtypes = [ctypes.c_void_p]
        lib.shaderc_result_get_error_message.restype = ctypes.c_char_p
        lib.shaderc_result_get_length.argtypes = [ctypes.c_void_p]
        lib.shaderc_result_get_length.restype = ctypes.c_size_t
        lib.shaderc_result_get_bytes.argtypes = [ctypes.c_void_p]
        lib.shaderc_result_get_bytes.restype = ctypes.c_void_p

        comp = lib.shaderc_compiler_initialize()
        opts = lib.shaderc_compile_options_initialize()
        # shaderc_optimization_level_performance = 2, shaderc_target_env_vulkan = 0, vulkan_1_1 = (1<<22)|(1<<12)
        lib.shaderc_compile_options_set_optimization_level(opts, 2)
        lib.shaderc_compile_options_set_target_env(opts, 0, (1 << 22) | (1 << 12))

        try:
            for short_name, macro in VULKAN_SHADER_KERNELS:
                full_src = f"#version 450\n#define {macro} 1\n#line 1\n{glsl_body}".encode("utf-8")
                res = lib.shaderc_compile_into_spv(
                    comp, full_src, len(full_src), 2, f"{short_name}.comp".encode("utf-8"), b"main", opts
                )
                try:
                    status = lib.shaderc_result_get_compilation_status(res)
                    if status != 0:
                        err_raw = lib.shaderc_result_get_error_message(res)
                        err_msg = err_raw.decode("utf-8", errors="replace") if err_raw else f"status={status}"
                        raise RuntimeError(f"SPIR-V compilation failed for {macro}:\n{err_msg}")
                    nbytes = lib.shaderc_result_get_length(res)
                    ptr = lib.shaderc_result_get_bytes(res)
                    spv_bytes = ctypes.string_at(ptr, nbytes)
                    results[short_name] = spv_bytes
                finally:
                    lib.shaderc_result_release(res)
        finally:
            lib.shaderc_compile_options_release(opts)
            lib.shaderc_compiler_release(comp)
        return results

    glslc_exe = shutil.which("glslc")
    if not glslc_exe:
        for vk_root in _vulkan_sdk_roots():
            for rel_glslc in ("Bin/glslc.exe", "bin/glslc"):
                cand_glslc = vk_root / rel_glslc
                if cand_glslc.is_file():
                    glslc_exe = str(cand_glslc)
                    break
            if glslc_exe:
                break
    if glslc_exe:
        with tempfile.TemporaryDirectory() as tmp:
            for short_name, macro in VULKAN_SHADER_KERNELS:
                in_file = Path(tmp) / f"{short_name}.comp"
                out_file = Path(tmp) / f"{short_name}.spv"
                in_file.write_text(f"#version 450\n#define {macro} 1\n#line 1\n{glsl_body}", encoding="utf-8")
                proc = subprocess.run(
                    [glslc_exe, "--target-env=vulkan1.1", "-O", str(in_file), "-o", str(out_file)],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"glslc failed for {macro}:\n{proc.stderr}")
                results[short_name] = out_file.read_bytes()
        return results

    raise FileNotFoundError("Could not locate shaderc_shared library or glslc to compile Vulkan SPIR-V shaders.")


def format_c_byte_array(name: str, data: bytes) -> str:
    lines = [f"alignas(16) static const unsigned char {name}[{len(data)}] = {{"]
    chunk = 20
    for i in range(0, len(data), chunk):
        part = ", ".join(f"0x{b:02x}" for b in data[i : i + chunk])
        lines.append(f"    {part},")
    lines.append("};")
    return "\n".join(lines)


def format_c_u32_array(name: str, data: bytes) -> str:
    assert len(data) % 4 == 0, f"SPIR-V size not 4-byte aligned: {len(data)}"
    words = struct.unpack(f"<{len(data) // 4}I", data)
    lines = [
        f"alignas(16) static const uint32_t {name}[{len(words)}] = {{",
    ]
    chunk = 10
    for i in range(0, len(words), chunk):
        part = ", ".join(f"0x{w:08x}u" for w in words[i : i + chunk])
        lines.append(f"    {part},")
    lines.append("};")
    return "\n".join(lines)


def format_c_string_literal(name: str, text: str) -> str:
    lines = [f"static const char {name}[] ="]
    for raw_line in text.splitlines(keepends=True):
        escaped = (
            raw_line.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r", "")
            .replace("\n", "\\n")
        )
        lines.append(f'    "{escaped}"')
    lines[-1] += ";"
    return "\n".join(lines)


def compile_metal_msl_from_spirv(spv_map: dict[str, bytes]) -> dict[str, str] | None:
    spvc_path = locate_spirv_cross_lib()
    if spvc_path is None:
        return None

    lib = ctypes.CDLL(str(spvc_path))

    class SpvcMslResourceBinding2(ctypes.Structure):
        _fields_ = [
            ("stage", ctypes.c_uint),
            ("desc_set", ctypes.c_uint),
            ("binding", ctypes.c_uint),
            ("count", ctypes.c_uint),
            ("msl_buffer", ctypes.c_uint),
            ("msl_texture", ctypes.c_uint),
            ("msl_sampler", ctypes.c_uint),
        ]

    lib.spvc_context_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.spvc_context_create.restype = ctypes.c_int
    lib.spvc_context_destroy.argtypes = [ctypes.c_void_p]
    lib.spvc_context_get_last_error_string.argtypes = [ctypes.c_void_p]
    lib.spvc_context_get_last_error_string.restype = ctypes.c_char_p
    lib.spvc_context_parse_spirv.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.spvc_context_parse_spirv.restype = ctypes.c_int
    lib.spvc_context_create_compiler.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.spvc_context_create_compiler.restype = ctypes.c_int
    lib.spvc_compiler_create_compiler_options.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.spvc_compiler_create_compiler_options.restype = ctypes.c_int
    lib.spvc_compiler_options_set_uint.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
    lib.spvc_compiler_options_set_uint.restype = ctypes.c_int
    lib.spvc_compiler_install_compiler_options.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.spvc_compiler_install_compiler_options.restype = ctypes.c_int
    lib.spvc_msl_resource_binding_init_2.argtypes = [ctypes.POINTER(SpvcMslResourceBinding2)]
    lib.spvc_compiler_msl_add_resource_binding_2.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SpvcMslResourceBinding2),
    ]
    lib.spvc_compiler_msl_add_resource_binding_2.restype = ctypes.c_int
    lib.spvc_compiler_compile.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.spvc_compiler_compile.restype = ctypes.c_int
    lib.spvc_compiler_msl_needs_buffer_size_buffer.argtypes = [ctypes.c_void_p]
    lib.spvc_compiler_msl_needs_buffer_size_buffer.restype = ctypes.c_ubyte

    ctx = ctypes.c_void_p()
    if lib.spvc_context_create(ctypes.byref(ctx)) != 0:
        raise RuntimeError("spvc_context_create failed")

    SPVC_BACKEND_MSL = 3
    SPVC_CAPTURE_TAKE_OWNERSHIP = 1
    SPVC_STAGE_COMPUTE = 5
    SPVC_MSL_BIT = 0x8000000
    SPVC_OPT_MSL_VERSION = 17 | SPVC_MSL_BIT
    SPVC_OPT_MSL_PLATFORM = 31 | SPVC_MSL_BIT
    MSL_MACOS = 1

    msl_map: dict[str, str] = {}
    try:
        for short_name, _macro in VULKAN_SHADER_KERNELS:
            blob = spv_map[short_name]
            words = (ctypes.c_uint32 * (len(blob) // 4)).from_buffer_copy(blob)
            ir = ctypes.c_void_p()
            if lib.spvc_context_parse_spirv(ctx, words, len(words), ctypes.byref(ir)) != 0:
                err = lib.spvc_context_get_last_error_string(ctx)
                raise RuntimeError(f"SPIR-V parse failed for {short_name}: {err}")
            comp = ctypes.c_void_p()
            if lib.spvc_context_create_compiler(ctx, SPVC_BACKEND_MSL, ir, SPVC_CAPTURE_TAKE_OWNERSHIP, ctypes.byref(comp)) != 0:
                raise RuntimeError(f"spvc_context_create_compiler failed for {short_name}")

            opts = ctypes.c_void_p()
            lib.spvc_compiler_create_compiler_options(comp, ctypes.byref(opts))
            lib.spvc_compiler_options_set_uint(opts, SPVC_OPT_MSL_VERSION, 20300)  # Metal 2.3+
            lib.spvc_compiler_options_set_uint(opts, SPVC_OPT_MSL_PLATFORM, MSL_MACOS)
            lib.spvc_compiler_install_compiler_options(comp, opts)

            # Map SSBO bindings 0..27 -> [[buffer(0..27)]], Push Constants -> [[buffer(30)]]
            for b_idx in range(28):
                rb = SpvcMslResourceBinding2()
                lib.spvc_msl_resource_binding_init_2(ctypes.byref(rb))
                rb.stage = SPVC_STAGE_COMPUTE
                rb.desc_set = 0
                rb.binding = b_idx
                rb.count = 1
                rb.msl_buffer = b_idx
                lib.spvc_compiler_msl_add_resource_binding_2(comp, ctypes.byref(rb))

            pc_rb = SpvcMslResourceBinding2()
            lib.spvc_msl_resource_binding_init_2(ctypes.byref(pc_rb))
            pc_rb.stage = SPVC_STAGE_COMPUTE
            pc_rb.desc_set = 0xFFFFFFFF  # SPVC_MSL_PUSH_CONSTANT_DESC_SET
            pc_rb.binding = 0
            pc_rb.count = 1
            pc_rb.msl_buffer = 30
            lib.spvc_compiler_msl_add_resource_binding_2(comp, ctypes.byref(pc_rb))

            out_cstr = ctypes.c_char_p()
            if lib.spvc_compiler_compile(comp, ctypes.byref(out_cstr)) != 0 or not out_cstr.value:
                err = lib.spvc_context_get_last_error_string(ctx)
                raise RuntimeError(f"MSL translation failed for {short_name}: {err}")
            if lib.spvc_compiler_msl_needs_buffer_size_buffer(comp):
                raise RuntimeError(f"MSL shader {short_name} unexpectedly requires an auxiliary buffer-size buffer")

            msl_map[short_name] = out_cstr.value.decode("utf-8")
    finally:
        lib.spvc_context_destroy(ctx)

    return msl_map


def build_spirv_and_msl_headers() -> tuple[int, int]:
    spirv_hdr = NATIVE_DIR / "embedded_spirv.h"
    msl_hdr = NATIVE_DIR / "embedded_msl.h"
    try:
        spv_map = compile_vulkan_spirv_all()
    except FileNotFoundError:
        if spirv_hdr.is_file():
            print("      [Note] shaderc/glslc not found; reusing existing native/embedded_spirv.h")
            return 0, 0
        raise

    sections = [
        "#pragma once",
        "// Auto-generated by build.py from native/vk_shaders.glsl - DO NOT EDIT MANUALLY",
        "#include <cstddef>",
        "#include <cstdint>",
    ]
    total_spv_bytes = 0
    for short_name, _macro in VULKAN_SHADER_KERNELS:
        blob = spv_map[short_name]
        total_spv_bytes += len(blob)
        sections.append(format_c_u32_array(f"g_spv_{short_name}", blob))

    spirv_hdr.write_text("\n\n".join(sections) + "\n", encoding="utf-8")

    msl_map = compile_metal_msl_from_spirv(spv_map)
    total_msl_bytes = 0
    if msl_map is not None:
        msl_sections = [
            "#pragma once",
            "// Auto-generated by build.py via SPIRV-Cross (Metal Shading Language 2.3) - DO NOT EDIT MANUALLY",
        ]
        for short_name, _macro in VULKAN_SHADER_KERNELS:
            src = msl_map[short_name]
            total_msl_bytes += len(src.encode("utf-8"))
            msl_sections.append(format_c_string_literal(f"g_msl_{short_name}", src))

        clear_msl = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "struct ClearPC { uint count; uint val; };\n"
            "kernel void main0(device uint* dst [[buffer(0)]], constant ClearPC& pc [[buffer(30)]], "
            "uint3 gid [[thread_position_in_grid]]) {\n"
            "    if (gid.x < pc.count) { dst[gid.x] = pc.val; }\n"
            "}\n"
        )
        copy_msl = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "struct CopyPC { uint count; };\n"
            "kernel void main0(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], "
            "constant CopyPC& pc [[buffer(30)]], uint3 gid [[thread_position_in_grid]]) {\n"
            "    if (gid.x < pc.count) { dst[gid.x] = src[gid.x]; }\n"
            "}\n"
        )
        msl_sections.append(format_c_string_literal("g_msl_clear_u32", clear_msl))
        msl_sections.append(format_c_string_literal("g_msl_copy_u32", copy_msl))
        total_msl_bytes += len(clear_msl) + len(copy_msl)
        msl_hdr.write_text("\n\n".join(msl_sections) + "\n", encoding="utf-8")
    elif not msl_hdr.is_file() and sys.platform == "darwin":
        raise FileNotFoundError("Could not locate SPIRV-Cross library and native/embedded_msl.h does not exist.")

    return total_spv_bytes, total_msl_bytes


def build_cuda_header() -> tuple[int, int]:
    nvrtc_path = locate_nvrtc_dll()
    header_path = NATIVE_DIR / "embedded_kernels.h"
    if nvrtc_path is None:
        if sys.platform == "darwin":
            # macOS builds omit CUDA via native/cuda_backend.h (#if defined(__APPLE__))
            return 0, 0
        if header_path.is_file():
            print("      [Note] NVRTC not found; reusing existing native/embedded_kernels.h")
            return 0, 0
        raise FileNotFoundError("Could not locate NVRTC and native/embedded_kernels.h does not exist.")

    cu_src = (NATIVE_DIR / "kernels.cu").read_bytes()
    shared_hdr = (NATIVE_DIR / "shared_types.h").read_bytes()
    headers = [(b"shared_types.h", shared_hdr)]

    print(f"[1/4] Compiling CUDA kernels via {nvrtc_path.name} (with shared_types.h) ...")
    cubin_sm89 = nvrtc_compile(nvrtc_path, cu_src, headers, b"--gpu-architecture=sm_89", want_cubin=True)
    ptx_fallback = nvrtc_compile(nvrtc_path, cu_src, headers, b"--gpu-architecture=compute_80", want_cubin=False)

    header_code = "\n\n".join([
        "#pragma once",
        "// Auto-generated by build.py - DO NOT EDIT MANUALLY",
        "constexpr int EMBEDDED_CUBIN_MAJOR = 8;",
        "constexpr int EMBEDDED_CUBIN_MINOR = 9;",
        format_c_byte_array("g_embedded_cubin", cubin_sm89),
        format_c_byte_array("g_embedded_ptx", ptx_fallback),
        "",
    ])
    header_path.write_text(header_code, encoding="utf-8")
    return len(cubin_sm89), len(ptx_fallback)


def build_host_library() -> Path:
    cubin_len, ptx_len = build_cuda_header()
    if cubin_len > 0:
        print(f"      sm_89 CUBIN: {cubin_len:,} bytes | compute_80 PTX: {ptx_len:,} bytes")

    print(f"[2/4] Compiling {len(VULKAN_SHADER_KERNELS)} Vulkan 1.1 SPIR-V & macOS Metal MSL compute shaders ...")
    spv_total, msl_total = build_spirv_and_msl_headers()
    if spv_total > 0:
        print(f"      SPIR-V bundle: {spv_total:,} bytes ({len(VULKAN_SHADER_KERNELS)} modules -> embedded_spirv.h)")
    if msl_total > 0:
        print(f"      Metal MSL bundle: {msl_total:,} bytes ({len(VULKAN_SHADER_KERNELS) + 2} kernels -> embedded_msl.h)")

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_TMP.mkdir(parents=True, exist_ok=True)
    cpp_file = NATIVE_DIR / "solver_host.cpp"

    if sys.platform == "win32":
        vcvars_path = locate_vcvars64()
        out_lib = BIN_DIR / "gpu_xpbd.dll"
        print("[3/4] Compiling multi-backend C++20 host DLL via MSVC ...")
        bat_file = BUILD_TMP / "compile_msvc.bat"
        bat_file.write_text(
            "@echo off\r\n"
            f'call "{vcvars_path}" >nul\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            f'cl.exe /nologo /O2 /Oi /Ot /DNDEBUG /std:c++20 /EHsc /MD /LD '
            f'/I"{NATIVE_DIR}" "{cpp_file}" '
            f'/Fo"{BUILD_TMP}\\\\" '
            f'/link /IMPLIB:"{BUILD_TMP}\\gpu_xpbd.lib" /OUT:"{out_lib}"\r\n',
            encoding="utf-8",
        )
        proc = subprocess.run([str(bat_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"MSVC compilation failed with exit code {proc.returncode}")
    elif sys.platform == "darwin":
        out_lib = BIN_DIR / "libgpu_xpbd.dylib"
        print("[3/4] Compiling multi-backend Objective-C++20 host dylib (Metal + Vulkan) via Apple Clang ...")
        proc = subprocess.run(
            [
                "clang++", "-x", "objective-c++", "-std=c++20", "-fobjc-arc",
                "-O3", "-DNDEBUG", "-dynamiclib",
                "-install_name", "@rpath/libgpu_xpbd.dylib",
                "-Wl,-rpath,@loader_path",
                "-fvisibility=hidden", f"-I{NATIVE_DIR}", str(cpp_file),
                "-framework", "Metal", "-framework", "Foundation",
                "-o", str(out_lib),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Apple Clang compilation failed:\n{proc.stderr}")
        mvk_src = locate_moltenvk_dylib()
        if mvk_src is not None:
            mvk_dst = BIN_DIR / "libMoltenVK.dylib"
            if not mvk_dst.is_file() or mvk_dst.stat().st_size != mvk_src.stat().st_size:
                shutil.copy2(mvk_src, mvk_dst)
            print(f"      Bundled MoltenVK runtime: {mvk_dst} ({mvk_dst.stat().st_size:,} bytes)")
    else:
        out_lib = BIN_DIR / "libgpu_xpbd.so"
        cxx = shutil.which("clang++") or shutil.which("g++") or "c++"
        print(f"[3/4] Compiling multi-backend C++20 host shared library via {cxx} ...")
        proc = subprocess.run(
            [
                cxx, "-std=c++20", "-O3", "-DNDEBUG", "-shared", "-fPIC",
                "-fvisibility=hidden", f"-I{NATIVE_DIR}", str(cpp_file), "-ldl", "-o", str(out_lib),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Linux C++ compilation failed:\n{proc.stderr}")

    print(f"      Built library: {out_lib} ({out_lib.stat().st_size:,} bytes)")
    return out_lib


def package_extension_zip(out_zip: Path) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    foreign_bin_exts = {
        "win32": {".dylib", ".so"},
        "darwin": {".dll", ".so"},
    }.get(sys.platform, {".dll", ".dylib"})
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(ADDON_DIR.rglob("*")):
            if file_path.is_dir():
                continue
            rel = file_path.relative_to(ADDON_DIR)
            if "__pycache__" in rel.parts or file_path.suffix == ".pyc":
                continue
            if any(part.startswith(".") for part in rel.parts):
                continue
            if rel.parts and rel.parts[0] == "bin" and file_path.suffix.lower() in foreign_bin_exts:
                continue
            zf.write(file_path, arcname=str(rel).replace("\\", "/"))
    print(f"[4/4] Packaged Blender 5.3 extension zip: {out_zip} ({out_zip.stat().st_size:,} bytes)")
    return out_zip


if __name__ == "__main__":
    if "--compile-spirv-only" in sys.argv:
        spv_total, msl_total = build_spirv_and_msl_headers()
        print(
            f"Compiled {len(VULKAN_SHADER_KERNELS)} shaders -> "
            f"SPIR-V ({spv_total:,} B) + MSL ({msl_total:,} B)"
        )
        sys.exit(0)

    build_host_library()
    if "--package" in sys.argv:
        manifest = tomllib.loads((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
        ver = manifest["version"]
        plat_tag = "macos_arm64" if sys.platform == "darwin" else ("linux_x64" if sys.platform != "win32" else "windows_x64")
        zip_path = ROOT / "dist" / f"gpu_xpbd_cloth-{ver}-{plat_tag}.zip"
        package_extension_zip(zip_path)
