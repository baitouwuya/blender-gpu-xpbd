#!/usr/bin/env python3
"""Fetch the pinned official Slang compiler for build-time shader generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


VERSION = "2026.22.1"
RELEASE_TAG = f"v{VERSION}"
ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / ".cache" / "tools" / "slang" / VERSION
INSTALL_ROOT = CACHE_ROOT / "dist"
MANIFEST_PATH = CACHE_ROOT / "manifest.json"

ASSETS = {
    "macos-arm64": {
        "name": f"slang-{VERSION}-macos-aarch64.tar.gz",
        "sha256": "1d5370a07be409b94685ea4bd84b7bd191313a6b1fae8795f451009bc0dc3fd7",
    },
    "windows-x64": {
        "name": f"slang-{VERSION}-windows-x86_64.zip",
        "sha256": "e72344f7b0323cec8b039c534caaf4680e7ba629489fc796ea4c7f7adb7deb68",
    },
    "linux-x64": {
        "name": f"slang-{VERSION}-linux-x86_64.tar.gz",
        "sha256": "37156099ebaabf62cd92522eba55eb93b8663e65ea3be618ce015d9a8edda6bc",
    },
}


def host_key() -> str:
    system = sys.platform
    machine = platform.machine().lower()
    if system == "darwin" and machine in {"arm64", "aarch64"}:
        return "macos-arm64"
    if system == "win32" and machine in {"amd64", "x86_64"}:
        return "windows-x64"
    if system.startswith("linux") and machine in {"amd64", "x86_64"}:
        return "linux-x64"
    raise RuntimeError(f"Unsupported Slang host: {system}/{machine}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_compiler(root: Path) -> Path:
    matches = sorted(p for p in root.rglob("slangc") if p.is_file())
    if not matches:
        matches = sorted(p for p in root.rglob("slangc.exe") if p.is_file())
    if len(matches) != 1:
        raise RuntimeError(f"Expected one slangc in {root}, found {matches}")
    compiler = matches[0]
    if os.name != "nt":
        compiler.chmod(compiler.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return compiler


def verify_compiler(compiler: Path) -> None:
    env = os.environ.copy()
    lib_dir = compiler.parent.parent / "lib"
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib_dir), env.get("DYLD_LIBRARY_PATH", "")]))
    elif os.name == "nt":
        env["PATH"] = os.pathsep.join([str(lib_dir), env.get("PATH", "")])
    else:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib_dir), env.get("LD_LIBRARY_PATH", "")]))
    result = subprocess.run([str(compiler), "-version"], capture_output=True, text=True, check=True, env=env)
    text = (result.stdout + result.stderr).strip()
    if VERSION not in text:
        raise RuntimeError(f"slangc version mismatch: expected {VERSION}, got {text!r}")


def install(asset: dict[str, str], force: bool) -> Path:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    compiler_path = INSTALL_ROOT / "bin" / ("slangc.exe" if os.name == "nt" else "slangc")
    if compiler_path.exists() and not force:
        verify_compiler(compiler_path)
        return compiler_path

    archive = CACHE_ROOT / asset["name"]
    url = f"https://github.com/shader-slang/slang/releases/download/{RELEASE_TAG}/{asset['name']}"
    if force or not archive.exists():
        print(f"Downloading {url}", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
    actual = sha256(archive)
    if actual != asset["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {archive}: expected {asset['sha256']}, got {actual}")

    with tempfile.TemporaryDirectory(prefix="slang-", dir=CACHE_ROOT) as tmp:
        extraction = Path(tmp) / "payload"
        extraction.mkdir()
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as package:
                package.extractall(extraction)
        else:
            with tarfile.open(archive, "r:gz") as package:
                package.extractall(extraction)
        staged = find_compiler(extraction)
        if INSTALL_ROOT.exists():
            shutil.rmtree(INSTALL_ROOT)
        shutil.copytree(extraction, INSTALL_ROOT)
        compiler_path = INSTALL_ROOT / staged.relative_to(extraction)
    verify_compiler(compiler_path)
    manifest = {
        "version": VERSION,
        "release_tag": RELEASE_TAG,
        "asset": asset["name"],
        "sha256": asset["sha256"],
        "compiler": str(compiler_path.relative_to(ROOT)),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return compiler_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--print-path", action="store_true")
    args = parser.parse_args()
    key = host_key()
    asset = ASSETS[key]
    compiler = INSTALL_ROOT / "bin" / ("slangc.exe" if os.name == "nt" else "slangc")
    if args.offline:
        if not compiler.exists():
            raise RuntimeError(f"Offline Slang cache is missing: {compiler}")
        verify_compiler(compiler)
    else:
        compiler = install(asset, args.force)
    if args.print_path:
        print(compiler)
    else:
        print(f"slangc {VERSION}: {compiler}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
