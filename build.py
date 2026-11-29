#!/usr/bin/env python3
"""
Unified XPBD Multi-Physics Engine (v1.0) — Cross-Platform Build & Packaging Script

1. Compiles single-source Slang compute shaders (`shaders/`) via `tools/compile_shaders.py`
   into embedded MSL 3.0, Vulkan 1.1 SPIR-V 1.3, and portable CUDA C++ headers.
2. On Windows/Linux CUDA build hosts with NVRTC available, precompiles embedded sm_89 CUBIN
   plus compute_80 PTX into `native/generated/world_shaders_cuda.h` so end users require zero CUDA Toolkit.
3. Compiles the single Unified XPBD World native library (`libgpu_xpbd_world.{dylib,dll,so}`)
   with Metal + Vulkan + CUDA Compute RHI and verifies C ABI v1.0 (10000).
4. Packages a clean Blender 5.3+ extension zip archive (`dist/gpu_xpbd_cloth-1.0.0-<platform>.zip`).
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import os
import re
import shutil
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
GENERATED_DIR = NATIVE_DIR / "generated"
ADDON_DIR = ROOT / "addon" / "gpu_xpbd_cloth"
BIN_DIR = ADDON_DIR / "bin"
BUILD_TMP = ROOT / "build"

MACOS_WORLD_LIBRARY = "libgpu_xpbd_world.dylib"
WINDOWS_WORLD_LIBRARY = "gpu_xpbd_world.dll"
LINUX_WORLD_LIBRARY = "libgpu_xpbd_world.so"

XPBD_WORLD_ABI_VERSION = 10000

REQUIRED_WORLD_EXPORTS: tuple[str, ...] = (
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

PLATFORM_REQUIRED_BINARIES: dict[str, tuple[str, ...]] = {
    "windows-x64": (f"bin/{WINDOWS_WORLD_LIBRARY}",),
    "macos-arm64": (f"bin/{MACOS_WORLD_LIBRARY}", "bin/libMoltenVK.dylib"),
    "linux-x64": (f"bin/{LINUX_WORLD_LIBRARY}",),
}

FORBIDDEN_LEGACY_BINARIES: tuple[str, ...] = (
    "bin/gpu_xpbd.dll",
    "bin/gpu_xpbd_fluid.dll",
    "bin/libgpu_xpbd.dylib",
    "bin/libgpu_xpbd_fluid.dylib",
    "bin/libgpu_xpbd.so",
    "bin/libgpu_xpbd_fluid.so",
)

FALLBACK_VCVARS_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
]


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
    candidates: list[Path] = [sdk_root / "lib" / "libMoltenVK.dylib" for sdk_root in _vulkan_sdk_roots()]
    candidates.extend([
        Path("/opt/homebrew/lib/libMoltenVK.dylib"),
        Path("/usr/local/lib/libMoltenVK.dylib"),
    ])
    for p in candidates:
        if p.is_file():
            return p
    return None


def locate_nvrtc_dll() -> Path | None:
    if sys.platform == "darwin":
        return None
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


def format_c_byte_array(name: str, data: bytes) -> str:
    lines = [f"alignas(16) static const unsigned char {name}[{len(data)}] = {{"]
    chunk = 20
    for i in range(0, len(data), chunk):
        part = ", ".join(f"0x{b:02x}" for b in data[i : i + chunk])
        lines.append(f"    {part},")
    lines.append("};")
    return "\n".join(lines)


def locate_slang_cuda_prelude() -> Path | None:
    slang_root = ROOT / ".cache" / "tools" / "slang"
    if slang_root.is_dir():
        matches = sorted(slang_root.rglob("slang-cuda-prelude.h"), reverse=True)
        if matches:
            return matches[0]
    return None


def nvrtc_compile_binary(
    nvrtc_dll_path: Path,
    cu_source: bytes,
    arch_flag: bytes,
    output_kind: str,
) -> bytes:
    bin_dir = str(nvrtc_dll_path.parent)
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    nvrtc = ctypes.CDLL(str(nvrtc_dll_path))

    prelude_path = locate_slang_cuda_prelude()
    headers_arr = None
    names_arr = None
    num_headers = 0
    if prelude_path is not None and prelude_path.is_file():
        prelude_bytes = prelude_path.read_bytes()
        headers_arr = (ctypes.c_char_p * 1)(prelude_bytes)
        names_arr = (ctypes.c_char_p * 1)(b"slang-cuda-prelude.h")
        num_headers = 1

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cu_source, b"world_shaders.cu", num_headers, headers_arr, names_arr)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

    opts = [arch_flag, b"--use_fast_math", b"-std=c++17"]
    if prelude_path is not None:
        opts.append(f"-I{prelude_path.parent}".encode("utf-8"))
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
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile ({arch_flag.decode()}) failed (rc={rc}):\n{log_text}")
    if log_text:
        print(f"[NVRTC {arch_flag.decode()} log]\n{log_text}")

    if output_kind == "ptx":
        get_size = nvrtc.nvrtcGetPTXSize
        get_binary = nvrtc.nvrtcGetPTX
    elif output_kind == "cubin":
        try:
            get_size = nvrtc.nvrtcGetCUBINSize
            get_binary = nvrtc.nvrtcGetCUBIN
        except AttributeError as exc:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError("NVRTC does not expose nvrtcGetCUBINSize/nvrtcGetCUBIN") from exc
    else:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise ValueError(f"Unsupported NVRTC output kind: {output_kind}")

    out_sz = ctypes.c_size_t()
    if get_size(prog, ctypes.byref(out_sz)) != 0 or out_sz.value == 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC failed to query {output_kind} size")
    buf = ctypes.create_string_buffer(out_sz.value)
    if get_binary(prog, buf) != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC failed to retrieve {output_kind}")
    data = buf.raw
    if output_kind == "ptx" and not data.endswith(b"\x00"):
        data += b"\x00"
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return data


def embed_world_cuda_binaries() -> tuple[int, int]:
    """On Windows/Linux hosts with NVRTC, embed sm_89 CUBIN and compute_80 PTX."""
    nvrtc_path = locate_nvrtc_dll()
    if nvrtc_path is None:
        return 0, 0
    cuda_hdr = GENERATED_DIR / "world_shaders_cuda.h"
    text = cuda_hdr.read_text(encoding="utf-8")
    m = re.search(r'static const char g_world_cuda_source\[\]\s*=\s*R"([^(]*)\((.*?)\)\1";', text, flags=re.S)
    if not m:
        raise RuntimeError(f"Could not extract g_world_cuda_source from {cuda_hdr}")
    cu_src = m.group(2).encode("utf-8")
    ptx = nvrtc_compile_binary(
        nvrtc_path,
        cu_src,
        arch_flag=b"--gpu-architecture=compute_80",
        output_kind="ptx",
    )
    cubin = b""
    try:
        cubin = nvrtc_compile_binary(
            nvrtc_path,
            cu_src,
            arch_flag=b"--gpu-architecture=sm_89",
            output_kind="cubin",
        )
    except RuntimeError as exc:
        print(f"      NVRTC sm_89 CUBIN unavailable; keeping PTX fallback: {exc}")

    cubin_placeholder = (
        "static constexpr const unsigned char* g_world_cuda_cubin_sm89 = nullptr;\n"
        "static constexpr size_t g_world_cuda_cubin_sm89_size = 0u;"
    )
    ptx_placeholder = (
        "static constexpr const unsigned char* g_world_cuda_ptx = nullptr;\n"
        "static constexpr size_t g_world_cuda_ptx_size = 0u;"
    )
    if cubin_placeholder not in text or ptx_placeholder not in text:
        raise RuntimeError(f"Missing CUDA binary placeholder in {cuda_hdr}")
    cubin_replacement = (
        format_c_byte_array("g_world_cuda_cubin_sm89", cubin)
        + "\nstatic constexpr size_t g_world_cuda_cubin_sm89_size = sizeof(g_world_cuda_cubin_sm89);"
        if cubin
        else cubin_placeholder
    )
    ptx_replacement = (
        format_c_byte_array("g_world_cuda_ptx", ptx)
        + "\nstatic constexpr size_t g_world_cuda_ptx_size = sizeof(g_world_cuda_ptx);"
    )
    text = text.replace(cubin_placeholder, cubin_replacement, 1)
    text = text.replace(ptx_placeholder, ptx_replacement, 1)
    cuda_hdr.write_text(text, encoding="utf-8")
    print(f"      Embedded NVRTC compute_80 PTX via {nvrtc_path.name}: {len(ptx):,} bytes")
    if cubin:
        print(f"      Embedded NVRTC sm_89 CUBIN via {nvrtc_path.name}: {len(cubin):,} bytes")
    return len(cubin), len(ptx)


def compile_world_shaders(offline: bool = False) -> None:
    """Compile single-source Slang world shaders into native/generated/world_shaders_*.h."""
    script = ROOT / "tools" / "compile_shaders.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing Slang shader compiler script: {script}")
    cmd = [sys.executable, str(script)]
    if offline:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    embed_world_cuda_binaries()


def darwin_world_build_fingerprint() -> bytes:
    """Hash the native and shader build inputs independently of checkout timestamps."""
    inputs = [ROOT / "build.py", ROOT / "tools/compile_shaders.py", ROOT / "tools/fetch_slang.py"]
    inputs.extend(p for p in NATIVE_DIR.rglob("*")
                  if p.suffix in {".h", ".cpp", ".mm"} and GENERATED_DIR not in p.parents)
    inputs.extend(p for p in (ROOT / "shaders").rglob("*") if p.suffix in {".slang", ".metal", ".cu"})
    digest = hashlib.sha256()
    for path in sorted(inputs):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.digest()


def verify_arm64(path: Path) -> None:
    subprocess.run(["xcrun", "lipo", "-verify_arch", "arm64", str(path)], check=True)


def verify_darwin_world_freshness(lib_path: Path) -> None:
    verify_arm64(lib_path)
    proc = subprocess.run(
        ["xcrun", "otool", "-arch", "arm64", "-X", "-s", "__TEXT", "__xpbd_build", str(lib_path)],
        capture_output=True, text=True, check=True,
    )
    # The arm64 section dump prints an address followed by little-endian 32-bit words.
    words = [word for line in proc.stdout.splitlines() for word in line.split()[1:]]
    digest = darwin_world_build_fingerprint()
    expected = [f"{int.from_bytes(digest[i:i + 4], 'little'):08x}" for i in range(0, len(digest), 4)]
    if words != expected:
        raise RuntimeError(f"{lib_path}: stale or unstamped Darwin World library. Rebuild it from this source tree.")


def verify_world_library(lib_path: Path) -> None:
    """Verify exports and ABI version, plus the Darwin build fingerprint."""
    if sys.platform == "darwin":
        verify_darwin_world_freshness(lib_path)
    lib = ctypes.CDLL(str(lib_path))
    for name in REQUIRED_WORLD_EXPORTS:
        getattr(lib, name)
    lib.xpbd_world_abi_version.argtypes = []
    lib.xpbd_world_abi_version.restype = ctypes.c_uint32
    actual_abi = int(lib.xpbd_world_abi_version())
    if actual_abi != XPBD_WORLD_ABI_VERSION:
        raise RuntimeError(f"{lib_path}: xpbd_world_abi_version returned {actual_abi}, expected {XPBD_WORLD_ABI_VERSION}")
    print(f"      Verified Unified World ABI v{actual_abi} ({len(REQUIRED_WORLD_EXPORTS)} C ABI exports)")


def build_world_library(offline_slang: bool = False) -> Path:
    """Compile Slang shaders and build the Unified XPBD Multi-Physics World library."""
    if sys.platform == "darwin":
        darwin_fingerprint = darwin_world_build_fingerprint()
    print("[1/2] Compiling Unified XPBD Slang shaders (MSL + SPIR-V + CUDA) ...")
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
        print("[2/2] Compiling libgpu_xpbd_world.dylib (Metal + Vulkan + CUDA RHI) via Apple Clang ...")
        cxx = ["xcrun", "--sdk", "macosx", "clang++", "-arch", "arm64"]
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
                [*cxx, *extra, *common_flags, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Apple Clang failed compiling {src.name}:\n{proc.stderr}")
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            objs.append(obj)

        build_stamp = world_build / "darwin_world_fingerprint"
        build_stamp.write_bytes(darwin_fingerprint)
        proc = subprocess.run(
            [
                *cxx, "-dynamiclib", "-mmacosx-version-min=13.0",
                "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__xpbd_build", "-Xlinker", str(build_stamp),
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
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        mvk_src = locate_moltenvk_dylib()
        if mvk_src is not None:
            verify_arm64(mvk_src)
            mvk_dst = BIN_DIR / "libMoltenVK.dylib"
            shutil.copy2(mvk_src, mvk_dst)
            print(f"      Bundled MoltenVK runtime: {mvk_dst} ({mvk_dst.stat().st_size:,} bytes)")
    elif sys.platform == "win32":
        vcvars = locate_vcvars64()
        out_lib = BIN_DIR / WINDOWS_WORLD_LIBRARY
        print("[2/2] Compiling gpu_xpbd_world.dll (CUDA + Vulkan RHI) via MSVC ...")
        bat_file = world_build / "compile_world_msvc.bat"
        bat_file.write_text(
            "@echo off\r\n"
            f'call "{vcvars}" >nul\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            f'cl.exe /nologo /utf-8 /O2 /Oi /Ot /DNDEBUG /DXPBD_WORLD_BUILD_DLL /std:c++20 /EHsc /MD /LD '
            f'/I"{NATIVE_DIR}" /I"{NATIVE_DIR / "include"}" '
            f'/Tp"{rhi_metal}" "{rhi_vulkan}" "{rhi_cuda}" "{world_cpp}" "{cloth_hair_cpp}" "{fluid_rigid_cpp}" "{coupling_cpp}" '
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
        print(f"[2/2] Compiling {LINUX_WORLD_LIBRARY} (CUDA + Vulkan RHI) via {cxx} ...")
        proc = subprocess.run(
            [
                cxx, "-std=c++20", "-O3", "-DNDEBUG", "-shared", "-fPIC", "-pthread",
                "-fvisibility=hidden", f"-I{NATIVE_DIR}", f"-I{NATIVE_DIR / 'include'}",
                "-x", "c++", str(rhi_metal), str(rhi_vulkan), str(rhi_cuda), str(world_cpp),
                str(cloth_hair_cpp), str(fluid_rigid_cpp), str(coupling_cpp),
                "-ldl", "-o", str(out_lib),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Linux world build failed:\n{proc.stderr}")
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)

    print(f"      Built Unified World library: {out_lib} ({out_lib.stat().st_size:,} bytes)")
    verify_world_library(out_lib)
    return out_lib


def _host_manifest_platform() -> str:
    if sys.platform == "win32":
        return "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-x64"


def _parse_manifest(text: str) -> dict:
    if tomllib is not None:
        return tomllib.loads(text)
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
    """Verifies that packaged `blender_manifest.toml` platforms match bundled v1.0 native libraries 1-to-1."""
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
        for legacy_bin in FORBIDDEN_LEGACY_BINARIES:
            if legacy_bin in names:
                raise RuntimeError(f"Packaged zip {out_zip} contains purged legacy binary {legacy_bin}")
        if sys.platform == "darwin" and "macos-arm64" in declared:
            with tempfile.TemporaryDirectory(prefix="xpbd-verify-package-") as tmp:
                world_bin, moltenvk_bin = PLATFORM_REQUIRED_BINARIES["macos-arm64"]
                verify_darwin_world_freshness(Path(zf.extract(world_bin, tmp)))
                verify_arm64(Path(zf.extract(moltenvk_bin, tmp)))
    return manifest


def package_extension_zip(out_zip: Path) -> Path:
    host_plat = _host_manifest_platform()
    world_lib_rel = PLATFORM_REQUIRED_BINARIES[host_plat][0]
    world_lib = ADDON_DIR / world_lib_rel
    if not world_lib.is_file():
        raise FileNotFoundError(f"Cannot package extension: missing Unified World library {world_lib}")
    verify_world_library(world_lib)
    for req_rel in PLATFORM_REQUIRED_BINARIES[host_plat][1:]:
        req_path = ADDON_DIR / req_rel
        if not req_path.is_file():
            raise FileNotFoundError(f"Cannot package extension: missing required runtime {req_path}")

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
        f"[Package] Packaged Blender 5.3 extension zip ({host_plat}): "
        f"{out_zip} ({out_zip.stat().st_size:,} bytes)"
    )
    return out_zip


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    if "--compile-world-shaders-only" in sys.argv:
        compile_world_shaders(offline=offline)
        sys.exit(0)

    build_world_library(offline_slang=offline)
    if "--package" in sys.argv:
        manifest = _parse_manifest((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
        ver = manifest["version"]
        plat_tag = "macos_arm64" if sys.platform == "darwin" else ("linux_x64" if sys.platform != "win32" else "windows_x64")
        zip_path = ROOT / "dist" / f"gpu_xpbd_cloth-{ver}-{plat_tag}.zip"
        package_extension_zip(zip_path)
