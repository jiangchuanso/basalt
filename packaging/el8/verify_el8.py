#!/usr/bin/env python3
"""Check that a staged Basalt EL8 archive can start on a stock glibc 2.28 host.

    python3 verify_el8.py <archive top directory> [max glibc, default 2.28]

The checks are static (binutils) plus one import probe with the bundled
interpreter. They cover the reasons a binary built on a newer distribution
fails on EL8: a higher GLIBC symbol version, a DT_NEEDED soname the target
cannot provide, a library that was not staged, a missing $ORIGIN rpath, or a
Python wheel that needs a newer glibc than the interpreter in the archive.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

OS_LIBS = re.compile(
    r"^(linux-vdso\.so\.1|ld-linux.*\.so\.[0-9]+|libc\.so\.6|libm\.so\.6|"
    r"libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|libutil\.so\.1|"
    r"libresolv\.so\.2|libgcc_s\.so\.1|libz\.so\.1|libstdc\+\+\.so\.6|"
    r"libgomp\.so\.1|libatomic\.so\.1|libmvec\.so\.1|libnuma\.so\.[0-9]+|"
    r"libelf\.so\.[0-9]+|libcrypt\.so\.[0-9]+|libffi\.so\.[0-9]+|"
    r"libudev\.so\.[0-9]+|libnss_[A-Za-z0-9_-]+\.so\.2)$")
DRIVER_LIBS = re.compile(r"^(libcuda\.so\.1|libnvidia-.*\.so.*|libnvcuvid\.so\.[0-9]+)$")
REQUIRED = (
    "bin/basalt", "bin/basalt-bench", "bin/basalt-vision",
    "serve", "data/flags.toml", "data/profiles", "requirements.txt", "uv.lock",
    "BUILD.json", "DEPLOY.txt",
    "SYSTEM-LIBS.txt", "verify-el8.py", "python/bin/python3", ".venv/bin/python",
)
RUNTIMES = ("libcudart.so", "libcublas.so", "libcublasLt.so", "libstdc++.so.6", "libgomp.so.1")
PROBE = "import numpy, jinja2, yaml, regex, tqdm, PIL, pypdf, psutil; print('deps ok')"


def vkey(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version))


def dynsyms(path: Path) -> str:
    proc = subprocess.run(["objdump", "-T", str(path)], capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else ""


def dynamic(path: Path) -> str:
    proc = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else ""


def needed(path: Path) -> list[str]:
    return re.findall(r"\(NEEDED\).*\[([^]]+)\]", dynamic(path))


def elf_files(root: Path) -> list[Path]:
    out = []
    for folder in (root / "bin", root / "lib"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            with path.open("rb") as fh:
                if fh.read(4) == b"\x7fELF":
                    out.append(path)
    return out


def main() -> int:
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: verify_el8.py <archive top directory> [max glibc]")
    root = Path(sys.argv[1]).resolve()
    max_glibc = sys.argv[2] if len(sys.argv) == 3 else "2.28"
    limit = f"GLIBC_{max_glibc}"
    fail = 0

    def err(message: str) -> None:
        nonlocal fail
        print(f"error: {message}", file=sys.stderr)
        fail = 1

    print(f"== {root}")
    for rel in REQUIRED:
        if not (root / rel).exists():
            err(f"{rel} is missing")
    if fail:
        return fail

    for tool in ("objdump", "readelf"):
        if subprocess.run(["which", tool], capture_output=True).returncode:
            err(f"{tool} is missing (install binutils)")
    if fail:
        return fail

    elfs = elf_files(root)
    if not elfs:
        err("no ELF files in bin/ or lib/")
        return fail

    print(f"== glibc baseline (<= {max_glibc})")
    for path in elfs:
        text = dynsyms(path)
        if "GLIBC_PRIVATE" in text:
            err(f"{path.name} uses GLIBC_PRIVATE")
        versions = sorted(set(re.findall(r"GLIBC_2\.[0-9]+", text)), key=vkey)
        if versions and vkey(versions[-1]) > vkey(limit):
            err(f"{path.name} needs {versions[-1]}, above {limit}")
        print(f"  {path.name}: {versions[-1] if versions else 'none'}")

    print("== DT_NEEDED")
    for path in elfs:
        for lib in needed(path):
            if (root / "lib" / lib).exists() or any((root / "lib").glob(lib)):
                print(f"  {path.name}: {lib} <- package")
            elif OS_LIBS.match(lib):
                print(f"  {path.name}: {lib} <- OS")
            elif DRIVER_LIBS.match(lib):
                print(f"  {path.name}: {lib} <- NVIDIA driver")
            else:
                err(f"{path.name} needs {lib}, which is neither bundled, OS nor driver")

    print("== rpath")
    for path in sorted((root / "bin").iterdir()):
        if not path.is_file() or path.suffix:
            continue
        info = dynamic(path)
        if "$ORIGIN/../lib" not in info:
            err(f"{path.name} has no $ORIGIN/../lib rpath")

    print("== bundled runtimes")
    for pattern in RUNTIMES:
        matches = list((root / "lib").glob(pattern + "*"))
        if not matches:
            err(f"lib/{pattern}* is missing")
        else:
            print(f"  lib/{pattern}*: {matches[0].name}")
    for path in (root / "lib").glob("libcuda.so*"):
        err(f"{path.name} is bundled; libcuda belongs to the host driver")
    for path in (root / "lib").glob("libnvidia-*.so*"):
        err(f"{path.name} is bundled; driver libraries must not be shipped")

    print("== C++ and OpenMP symbol versions")
    need = dynsyms_many(elfs)
    have = dynsyms_many([p for pattern in ("libstdc++.so.6*", "libgomp.so.1*")
                         for p in (root / "lib").glob(pattern)])
    for prefix in ("GLIBCXX", "CXXABI", "GOMP"):
        n = highest(need, prefix)
        h = highest(have, prefix)
        print(f"  {prefix}: need='{n or 'none'}' bundled='{h or 'none'}'")
        if n and not h:
            err(f"{prefix} is needed but no bundled runtime provides it")
        elif n and h and vkey(n) > vkey(h):
            err(f"the bundled runtime provides {h}, the engine needs {n}")

    print("== bundled Python")
    py = root / "python" / "bin" / "python3"
    version = subprocess.run([str(py), "--version"], capture_output=True, text=True)
    print(f"  {version.stdout.strip() or version.stderr.strip()}")
    if version.returncode or "3.12." not in (version.stdout + version.stderr):
        err("the bundled interpreter is not CPython 3.12")
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    probe = subprocess.run([str(root / ".venv" / "bin" / "python"), "-B", "-c", PROBE],
                           cwd=root, env=env, capture_output=True, text=True)
    print(f"  import probe: {probe.stdout.strip()}")
    if probe.returncode:
        err(f"import probe failed: {probe.stderr.strip()}")

    if fail:
        print(f"FAILED: {root} is not safe for a glibc {max_glibc} host.", file=sys.stderr)
    else:
        print(f"OK: {root} runs on glibc <= {max_glibc} with only the NVIDIA driver installed.")
    return fail


def dynsyms_many(paths: list[Path]) -> str:
    return "\n".join(dynsyms(p) for p in paths)


def highest(text: str, prefix: str) -> str:
    versions = set(re.findall(rf"{prefix}_[0-9]+\.[0-9]+(?:\.[0-9]+)?", text))
    return max(versions, key=vkey) if versions else ""


if __name__ == "__main__":
    sys.exit(main())
