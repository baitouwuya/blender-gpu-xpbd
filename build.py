#!/usr/bin/env python3
"""
Cross-Platform Multi-Backend Build Script for CUDA + Vulkan (+ macOS Metal slot) XPBD Cloth Solver.
1. Compiles native/kernels.cu + shared_types.h via NVRTC into sm_89 SASS CUBIN + compute_80 PTX (when NVRTC present).
2. Compiles native/vk_shaders.glsl via shaderc / glslc into Vulkan 1.1 SPIR-V (embedded_spirv.h).
   Metal kernels are native MSL sources compiled at runtime.
3. Compiles modular C++20 host library into bin/gpu_xpbd.{dll,dylib,so} (Windows MSVC, macOS Clang, Linux GCC/Clang).
4. Packages a standard Blender 5.3+ extension zip archive.
"""

from __future__ import annotations

import ast
import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # macOS Command Line Tools can ship Python 3.9.
    tomllib = None

ROOT = Path(__file__).resolve().parent
NATIVE_DIR = ROOT / "native"
ADDON_DIR = ROOT / "addon" / "gpu_xpbd_cloth"
BIN_DIR = ADDON_DIR / "bin"
BUILD_TMP = ROOT / "build"
MACOS_FLUID_LIBRARY = "libgpu_xpbd_fluid.dylib"
MACOS_WORLD_LIBRARY = "libgpu_xpbd_world.dylib"
WINDOWS_WORLD_LIBRARY = "gpu_xpbd_world.dll"
LINUX_WORLD_LIBRARY = "libgpu_xpbd_world.so"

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
    ("vol_accum", "KERNEL_VOL_ACCUM"),
    ("vol_denom", "KERNEL_VOL_DENOM"),
    ("vol_apply", "KERNEL_VOL_APPLY"),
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


def build_spirv_header() -> int:
    spirv_hdr = NATIVE_DIR / "embedded_spirv.h"
    try:
        spv_map = compile_vulkan_spirv_all()
    except FileNotFoundError:
        if spirv_hdr.is_file():
            print("      [Note] shaderc/glslc not found; reusing existing native/embedded_spirv.h")
            return 0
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

    return total_spv_bytes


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


def build_fluid_library() -> Path:
    """Build the native liquid module without replacing the cloth library or shaders."""
    if sys.platform == "darwin":
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        out_lib = BIN_DIR / MACOS_FLUID_LIBRARY
        subprocess.run([
            "clang++", "-x", "objective-c++", "-std=c++20", "-fobjc-arc",
            "-O3", "-DNDEBUG", "-mmacosx-version-min=13.0", "-dynamiclib", "-install_name", f"@rpath/{MACOS_FLUID_LIBRARY}",
            "-Wl,-rpath,@loader_path", "-fvisibility=hidden", str(NATIVE_DIR / "fluid_host.cpp"),
            "-framework", "Metal", "-framework", "Foundation", "-o", str(out_lib),
        ], check=True)
        print(f"      Built Metal liquid module: {out_lib} ({out_lib.stat().st_size:,} bytes)")
        verify_metal_fluid_library(out_lib)
        return out_lib
    if not (sys.platform == "win32" or sys.platform.startswith("linux")):
        raise RuntimeError("CUDA liquid can only be built for Windows and Linux")
    nvrtc_path = locate_nvrtc_dll()
    if nvrtc_path is None:
        raise FileNotFoundError("CUDA liquid requires NVRTC; set GPUXPBD_NVRTC_DLL to its library path")

    fluid_build = BUILD_TMP / "fluid"
    fluid_build.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src = (NATIVE_DIR / "fluid_kernels.cu").read_bytes()
    headers = [(b"fluid_types.h", (NATIVE_DIR / "fluid_types.h").read_bytes())]
    cubin = nvrtc_compile(nvrtc_path, src, headers, b"--gpu-architecture=sm_89", want_cubin=True)
    ptx = nvrtc_compile(nvrtc_path, src, headers, b"--gpu-architecture=compute_75", want_cubin=False)
    (fluid_build / "embedded_fluid_kernels.h").write_text("\n\n".join([
        "#pragma once",
        "// Auto-generated by build.py - DO NOT EDIT MANUALLY",
        format_c_byte_array("g_fluid_cubin", cubin),
        format_c_byte_array("g_fluid_ptx", ptx),
        "",
    ]), encoding="utf-8")

    cpp_file = NATIVE_DIR / "fluid_host.cpp"
    if sys.platform == "win32":
        vcvars = locate_vcvars64()
        out_lib = BIN_DIR / "gpu_xpbd_fluid.dll"
        bat_file = fluid_build / "compile_msvc.bat"
        bat_file.write_text(
            "@echo off\n"
            f'call "{vcvars}" >nul\n'
            "if errorlevel 1 exit /b 1\n"
            f'cl.exe /nologo /O2 /std:c++20 /EHsc /MD /LD /I"{fluid_build}" "{cpp_file}" '
            f'/Fo"{fluid_build / "fluid_host.obj"}" '
            f'/link /IMPLIB:"{fluid_build / "gpu_xpbd_fluid.lib"}" /OUT:"{out_lib}"\n',
            encoding="utf-8",
        )
        cmd = [str(bat_file)]
    else:
        out_lib = BIN_DIR / "libgpu_xpbd_fluid.so"
        cxx = shutil.which("clang++") or shutil.which("g++") or "c++"
        cmd = [cxx, "-std=c++20", "-O3", "-shared", "-fPIC", "-pthread", "-fvisibility=hidden",
               f"-I{fluid_build}", str(cpp_file), "-ldl", "-o", str(out_lib)]
    subprocess.run(cmd, check=True)
    print(f"      Built CUDA liquid module: {out_lib} ({out_lib.stat().st_size:,} bytes)")
    return out_lib


def build_host_library() -> Path:
    cubin_len, ptx_len = build_cuda_header()
    if cubin_len > 0:
        print(f"      sm_89 CUBIN: {cubin_len:,} bytes | compute_80 PTX: {ptx_len:,} bytes")

    if sys.platform == "darwin" and (NATIVE_DIR / "embedded_spirv.h").is_file():
        print("[2/4] Using checked-in cloth shaders; run --compile-spirv-only after shader changes.")
    else:
        print(f"[2/4] Compiling {len(VULKAN_SHADER_KERNELS)} Vulkan 1.1 SPIR-V compute shaders ...")
        spv_total = build_spirv_header()
        if spv_total > 0:
            print(f"      SPIR-V bundle: {spv_total:,} bytes ({len(VULKAN_SHADER_KERNELS)} modules -> embedded_spirv.h)")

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
    verify_host_library_abi(out_lib)
    audit_sibling_binaries_static(exclude=out_lib)
    return out_lib


def _extract_macho64_symbols(data: bytes) -> set[str]:
    """Reads defined global C symbols from a 64-bit Mach-O dylib (`LC_SYMTAB`) without external tools."""
    if len(data) < 32:
        return set()
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != 0xFEEDFACF:
        return set()
    _cputype, _cpusub, _filetype, ncmds, _sizeofcmds, _flags, _res = struct.unpack_from("<7I", data, 4)
    off = 32
    LC_SYMTAB = 0x2
    N_EXT = 0x01
    N_TYPE = 0x0E
    N_UNDF = 0x00
    syms: set[str] = set()
    for _ in range(ncmds):
        if off + 8 > len(data):
            break
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd == LC_SYMTAB and off + 24 <= len(data):
            _c, _cs, symoff, nsyms, stroff, strsize = struct.unpack_from("<6I", data, off)
            for i in range(nsyms):
                ent_off = symoff + i * 16
                if ent_off + 16 > len(data):
                    break
                n_strx, n_type, _n_sect, _n_desc, _n_val = struct.unpack_from("<IBBHQ", data, ent_off)
                if (n_type & N_EXT) and (n_type & N_TYPE) != N_UNDF and 0 < n_strx < strsize:
                    s_beg = stroff + n_strx
                    s_end = data.find(b"\x00", s_beg, stroff + strsize)
                    if s_end > s_beg:
                        raw_name = data[s_beg:s_end].decode("utf-8", errors="ignore")
                        syms.add(raw_name[1:] if raw_name.startswith("_") else raw_name)
            break
        if cmdsize < 8:
            break
        off += cmdsize
    return syms


def _load_core_binding_module():
    """Imports `core.binding` directly without executing `addon/gpu_xpbd_cloth/__init__.py` (`import bpy`)."""
    addon_str = str(ADDON_DIR)
    if addon_str not in sys.path:
        sys.path.insert(0, addon_str)
    import core.binding as cb  # type: ignore[import-not-found]
    return cb


def verify_host_library_abi(lib_path: Path) -> None:
    """Loads the host platform's native library and verifies ABI version, struct sizes, and exports."""
    cb = _load_core_binding_module()
    lib = ctypes.CDLL(str(lib_path))
    cb.validate_native_library_abi(lib, lib_path)
    print(
        f"      Verified ABI v{cb.EXPECTED_ABI_VERSION}: "
        f"Params={ctypes.sizeof(cb.GpuXpbdParams)}B, "
        f"GarmentConfig={ctypes.sizeof(cb.GpuXpbdGarmentConfig)}B, "
        f"Stats={ctypes.sizeof(cb.GpuXpbdStats)}B, "
        f"Effector={ctypes.sizeof(cb.GpuXpbdForceEffector)}B"
    )


def verify_metal_fluid_library(lib_path: Path) -> None:
    lib = ctypes.CDLL(str(lib_path))
    for name in ("gpuxpbd_fluid_create", "gpuxpbd_fluid_step", "gpuxpbd_fluid_destroy"):
        getattr(lib, name)
    for suffix, expected in (
        ("abi_version", 3), ("sizeof_params", 88), ("sizeof_body_desc", 68), ("sizeof_body_pose", 28),
        ("sizeof_emitter_sample", 32), ("sizeof_outflow", 56), ("max_particles", 300_000),
    ):
        fn = getattr(lib, "gpuxpbd_fluid_" + suffix)
        fn.argtypes, fn.restype = [], ctypes.c_int
        actual = fn()
        if actual != expected:
            raise RuntimeError(f"{lib_path}: gpuxpbd_fluid_{suffix} returned {actual}, expected {expected}")
    lib.gpuxpbd_fluid_available.argtypes, lib.gpuxpbd_fluid_available.restype = [], ctypes.c_int
    lib.gpuxpbd_fluid_last_error.argtypes, lib.gpuxpbd_fluid_last_error.restype = [], ctypes.c_char_p
    if lib.gpuxpbd_fluid_available() != 1:
        raise RuntimeError(f"{lib_path}: {lib.gpuxpbd_fluid_last_error().decode('utf-8', errors='replace')}")
    print("      Verified Liquid ABI v3 and Metal compute pipelines")


def compile_world_shaders(offline: bool = False) -> None:
    """Compile single-source Slang world shaders into native/generated/world_shaders_*.h."""
    script = ROOT / "tools" / "compile_shaders.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing Slang shader compiler script: {script}")
    cmd = [sys.executable, str(script)]
    if offline:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def verify_world_library(lib_path: Path) -> None:
    """Verify Unified XPBD World C ABI v1.0 library exports and ABI version."""
    lib = ctypes.CDLL(str(lib_path))
    required_exports = (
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
    for name in required_exports:
        getattr(lib, name)
    lib.xpbd_world_abi_version.argtypes = []
    lib.xpbd_world_abi_version.restype = ctypes.c_uint32
    actual_abi = int(lib.xpbd_world_abi_version())
    if actual_abi != 10000:
        raise RuntimeError(f"{lib_path}: xpbd_world_abi_version returned {actual_abi}, expected 10000")
    print(f"      Verified Unified World ABI v{actual_abi} ({len(required_exports)} C ABI exports)")


def build_world_library(offline_slang: bool = False) -> Path:
    """Compile Slang shaders and build the Unified XPBD Multi-Physics World library."""
    print("[World 1/2] Compiling Unified XPBD Slang shaders (MSL + SPIR-V + CUDA) ...")
    compile_world_shaders(offline=offline_slang)

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    world_build = BUILD_TMP / "world"
    world_build.mkdir(parents=True, exist_ok=True)

    rhi_vulkan = NATIVE_DIR / "rhi" / "rhi_vulkan.cpp"
    rhi_cuda = NATIVE_DIR / "rhi" / "rhi_cuda.cpp"
    rhi_metal = NATIVE_DIR / "rhi" / "rhi_metal.mm"
    world_cpp = NATIVE_DIR / "core" / "world.cpp"
    cloth_hair_cpp = NATIVE_DIR / "modules" / "cloth_hair_module.cpp"
    fluid_rigid_cpp = NATIVE_DIR / "modules" / "fluid_rigid_module.cpp"
    coupling_cpp = NATIVE_DIR / "modules" / "coupling_module.cpp"

    if sys.platform == "darwin":
        out_lib = BIN_DIR / MACOS_WORLD_LIBRARY
        print("[World 2/2] Compiling libgpu_xpbd_world.dylib (Metal + Vulkan + CUDA RHI) via Apple Clang ...")
        common_flags = [
            "-std=c++20", "-O3", "-DNDEBUG", "-mmacosx-version-min=13.0",
            "-fvisibility=hidden", f"-I{NATIVE_DIR}", f"-I{NATIVE_DIR / 'include'}",
        ]
        objs: list[Path] = []
        compile_units = [
            (rhi_metal, world_build / "rhi_metal.o", ["-x", "objective-c++", "-fobjc-arc"]),
            (rhi_vulkan, world_build / "rhi_vulkan.o", ["-x", "c++"]),
            (rhi_cuda, world_build / "rhi_cuda.o", ["-x", "c++"]),
            (world_cpp, world_build / "world.o", ["-x", "c++"]),
            (cloth_hair_cpp, world_build / "cloth_hair_module.o", ["-x", "c++"]),
            (fluid_rigid_cpp, world_build / "fluid_rigid_module.o", ["-x", "c++"]),
            (coupling_cpp, world_build / "coupling_module.o", ["-x", "c++"]),
        ]
        for src, obj, extra in compile_units:
            proc = subprocess.run(
                ["clang++", *extra, *common_flags, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Apple Clang failed compiling {src.name}:\n{proc.stderr}")
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            objs.append(obj)

        proc = subprocess.run(
            [
                "clang++", "-dynamiclib", "-mmacosx-version-min=13.0",
                "-install_name", f"@rpath/{MACOS_WORLD_LIBRARY}",
                "-Wl,-rpath,@loader_path", "-Wl,-dead_strip",
                *[str(o) for o in objs],
                "-framework", "Metal", "-framework", "Foundation",
                "-o", str(out_lib),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Apple Clang failed linking {out_lib.name}:\n{proc.stderr}")
        mvk_src = locate_moltenvk_dylib()
        if mvk_src is not None:
            mvk_dst = BIN_DIR / "libMoltenVK.dylib"
            if not mvk_dst.is_file() or mvk_dst.stat().st_size != mvk_src.stat().st_size:
                shutil.copy2(mvk_src, mvk_dst)
    elif sys.platform == "win32":
        vcvars = locate_vcvars64()
        out_lib = BIN_DIR / WINDOWS_WORLD_LIBRARY
        print("[World 2/2] Compiling gpu_xpbd_world.dll (CUDA + Vulkan RHI) via MSVC ...")
        bat_file = world_build / "compile_world_msvc.bat"
        bat_file.write_text(
            "@echo off\r\n"
            f'call "{vcvars}" >nul\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            f'cl.exe /nologo /O2 /Oi /Ot /DNDEBUG /DXPBD_WORLD_BUILD_DLL /std:c++20 /EHsc /MD /LD '
            f'/I"{NATIVE_DIR}" /I"{NATIVE_DIR / "include"}" '
            f'"{rhi_metal}" "{rhi_vulkan}" "{rhi_cuda}" "{world_cpp}" "{cloth_hair_cpp}" "{fluid_rigid_cpp}" "{coupling_cpp}" '
            f'/Fo"{world_build}\\\\" '
            f'/link /IMPLIB:"{world_build}\\gpu_xpbd_world.lib" /OUT:"{out_lib}"\r\n',
            encoding="utf-8",
        )
        proc = subprocess.run([str(bat_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"MSVC world build failed:\n{proc.stdout}\n{proc.stderr}")
    else:
        out_lib = BIN_DIR / LINUX_WORLD_LIBRARY
        cxx = shutil.which("clang++") or shutil.which("g++") or "c++"
        print(f"[World 2/2] Compiling {LINUX_WORLD_LIBRARY} (CUDA + Vulkan RHI) via {cxx} ...")
        proc = subprocess.run(
            [
                cxx, "-std=c++20", "-O3", "-DNDEBUG", "-shared", "-fPIC", "-pthread",
                "-fvisibility=hidden", f"-I{NATIVE_DIR}", f"-I{NATIVE_DIR / 'include'}",
                "-x", "c++", str(rhi_metal), str(rhi_vulkan), str(rhi_cuda), str(world_cpp), str(cloth_hair_cpp), str(fluid_rigid_cpp), str(coupling_cpp),
                "-ldl", "-o", str(out_lib),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Linux world build failed:\n{proc.stderr}")

    print(f"      Built Unified World library: {out_lib} ({out_lib.stat().st_size:,} bytes)")
    verify_world_library(out_lib)
    return out_lib


def audit_sibling_binaries_static(exclude: Path | None = None) -> None:
    """Audits non-host binaries in `bin/` (e.g. `libgpu_xpbd.dylib` when on Windows) for stale ABI symbols."""
    if not BIN_DIR.is_dir():
        return
    cb = _load_core_binding_module()

    dylib = BIN_DIR / "libgpu_xpbd.dylib"
    if dylib.is_file() and (exclude is None or dylib.resolve() != exclude.resolve()):
        syms = _extract_macho64_symbols(dylib.read_bytes())
        if syms:
            missing = [s for s in cb.REQUIRED_NATIVE_SYMBOLS if s not in syms]
            if missing:
                print(
                    f"      [WARN] Cross-platform binary {dylib.name} is missing ABI v{cb.EXPECTED_ABI_VERSION} "
                    f"exports ({', '.join(missing[:4])}{'...' if len(missing) > 4 else ''}). "
                    f"Run 'python3 build.py --package' on macOS before releasing macos_arm64."
                )


PLATFORM_REQUIRED_BINARIES: dict[str, tuple[str, ...]] = {
    "windows-x64": ("bin/gpu_xpbd.dll", f"bin/{WINDOWS_WORLD_LIBRARY}"),
    "macos-arm64": ("bin/libgpu_xpbd.dylib", f"bin/{MACOS_FLUID_LIBRARY}", f"bin/{MACOS_WORLD_LIBRARY}"),
    "linux-x64": ("bin/libgpu_xpbd.so", f"bin/{LINUX_WORLD_LIBRARY}"),
}


def _host_manifest_platform() -> str:
    if sys.platform == "win32":
        return "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-x64"


def _parse_manifest(text: str) -> dict:
    if tomllib is not None:
        return tomllib.loads(text)
    # On Python 3.9 only these two top-level Blender manifest fields are needed.
    top = re.split(r"(?m)^[ \t]*\[", text, maxsplit=1)[0]
    version = re.search(r"(?m)^version[ \t]*=[ \t]*([^\r\n]+)", top)
    platforms = re.search(r"(?m)^platforms[ \t]*=[ \t]*(\[[^\]]*\])", top)
    if version is None or platforms is None:
        raise RuntimeError("blender_manifest.toml must declare version and platforms")
    ver = ast.literal_eval(version[1].strip())
    plats = ast.literal_eval(platforms[1])
    if not isinstance(ver, str) or not isinstance(plats, list) or not all(isinstance(p, str) for p in plats):
        raise RuntimeError("Invalid version or platforms in blender_manifest.toml")
    return {"version": ver, "platforms": plats}


def _rewrite_manifest_platforms(manifest_text: str, platforms: list[str]) -> str:
    plat_literal = "[" + ", ".join(f'"{p}"' for p in platforms) + "]"
    patched, count = re.subn(
        r"(?m)^platforms\s*=\s*\[[^\]]*\]",
        f"platforms = {plat_literal}",
        manifest_text,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Failed to rewrite 'platforms = [...]' in blender_manifest.toml")
    parsed = _parse_manifest(patched)
    if parsed.get("platforms") != platforms:
        raise RuntimeError(f"Manifest rewrite validation failed: got {parsed.get('platforms')!r}, expected {platforms!r}")
    return patched


def verify_extension_zip(out_zip: Path, expected_platforms: list[str] | None = None) -> dict:
    """Verifies that packaged `blender_manifest.toml` platforms match bundled native libraries 1-to-1."""
    if not out_zip.is_file():
        raise FileNotFoundError(f"Extension zip not found: {out_zip}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        if "blender_manifest.toml" not in names:
            raise RuntimeError(f"Missing blender_manifest.toml in {out_zip}")
        manifest = _parse_manifest(zf.read("blender_manifest.toml").decode("utf-8"))
        declared = list(manifest.get("platforms", []))
        if not declared:
            raise RuntimeError(f"Empty platforms list in packaged {out_zip}/blender_manifest.toml")
        if expected_platforms is not None and declared != expected_platforms:
            raise RuntimeError(
                f"Packaged manifest platforms {declared!r} != expected {expected_platforms!r} in {out_zip}"
            )
        for plat in declared:
            if plat not in PLATFORM_REQUIRED_BINARIES:
                raise RuntimeError(f"Unsupported platform tag {plat!r} in {out_zip}/blender_manifest.toml")
        for plat, binaries in PLATFORM_REQUIRED_BINARIES.items():
            for bin_rel in binaries:
                if plat in declared and (bin_rel not in names or zf.getinfo(bin_rel).file_size <= 0):
                    raise RuntimeError(f"Packaged zip {out_zip} declares platform {plat!r} but is missing {bin_rel}")
                if plat not in declared and bin_rel in names:
                    raise RuntimeError(f"Packaged zip {out_zip} bundles undeclared foreign library {bin_rel} for {plat!r}")
        if "windows-x64" not in declared and "bin/gpu_xpbd_fluid.dll" in names:
            raise RuntimeError(f"Packaged zip {out_zip} bundles undeclared foreign library bin/gpu_xpbd_fluid.dll")
    return manifest


def package_extension_zip(out_zip: Path) -> Path:
    host_plat = _host_manifest_platform()
    host_lib = ADDON_DIR / PLATFORM_REQUIRED_BINARIES[host_plat][0]
    if not host_lib.is_file():
        raise FileNotFoundError(f"Cannot package extension: missing host native library {host_lib}")
    verify_host_library_abi(host_lib)
    if host_plat == "macos-arm64":
        fluid_lib = BIN_DIR / MACOS_FLUID_LIBRARY
        if not fluid_lib.is_file():
            raise FileNotFoundError(f"Cannot package extension: missing Metal liquid library {fluid_lib}")
        verify_metal_fluid_library(fluid_lib)
    world_lib_name = {
        "macos-arm64": MACOS_WORLD_LIBRARY,
        "windows-x64": WINDOWS_WORLD_LIBRARY,
        "linux-x64": LINUX_WORLD_LIBRARY,
    }[host_plat]
    world_lib = BIN_DIR / world_lib_name
    if not world_lib.is_file():
        raise FileNotFoundError(f"Cannot package extension: missing Unified World library {world_lib}")
    verify_world_library(world_lib)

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
            arcname = str(rel).replace("\\", "/")
            if arcname == "blender_manifest.toml":
                patched_toml = _rewrite_manifest_platforms(
                    file_path.read_text(encoding="utf-8"),
                    [host_plat],
                )
                zf.writestr(arcname, patched_toml.encode("utf-8"))
            else:
                zf.write(file_path, arcname=arcname)

    verify_extension_zip(out_zip, expected_platforms=[host_plat])
    print(
        f"[4/4] Packaged Blender 5.3 extension zip ({host_plat}): "
        f"{out_zip} ({out_zip.stat().st_size:,} bytes)"
    )
    return out_zip


if __name__ == "__main__":
    if "--compile-spirv-only" in sys.argv:
        spv_total = build_spirv_header()
        print(
            f"Compiled {len(VULKAN_SHADER_KERNELS)} shaders -> "
            f"SPIR-V ({spv_total:,} B)"
        )
        sys.exit(0)

    if "--compile-world-shaders-only" in sys.argv:
        compile_world_shaders(offline="--offline" in sys.argv)
        sys.exit(0)

    if "--world-only" in sys.argv:
        build_world_library(offline_slang="--offline" in sys.argv)
        sys.exit(0)

    if "--fluid-only" in sys.argv:
        build_fluid_library()
    else:
        build_host_library()
        if sys.platform == "darwin" or locate_nvrtc_dll() is not None:
            build_fluid_library()
        if (ROOT / "tools" / "compile_shaders.py").is_file():
            build_world_library(offline_slang="--offline" in sys.argv)
    if "--package" in sys.argv:
        manifest = _parse_manifest((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
        ver = manifest["version"]
        plat_tag = "macos_arm64" if sys.platform == "darwin" else ("linux_x64" if sys.platform != "win32" else "windows_x64")
        zip_path = ROOT / "dist" / f"gpu_xpbd_cloth-{ver}-{plat_tag}.zip"
        package_extension_zip(zip_path)
