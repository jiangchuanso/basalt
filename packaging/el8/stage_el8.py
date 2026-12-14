#!/usr/bin/env python3
"""Stage a Basalt archive that runs on EL8 (glibc 2.28) hosts.

Run in the same almalinux:8 container that built the engine, after a full
`cmake --build build`:

    python3 packaging/el8/stage_el8.py \
      --build-dir build --target linux-x64-el8 --tag v0.6.2-el8 \
      --out stage/basalt-v0.6.2-el8-linux-x64-el8 --cuda-home /usr/local/cuda-13.0

The archive has the upstream release layout under a top directory, plus:
  lib/            CUDA and C++ runtimes collected from the binaries, loaded via $ORIGIN/../lib
  python/         pinned standalone CPython 3.12 with the server wheels installed
  .venv/bin/python  relocatable launcher the engine looks for next to bin/
  BUILD.json, DEPLOY.txt, SYSTEM-LIBS.txt, verify-el8.py
The host needs only the NVIDIA driver and glibc 2.28 or newer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Standalone CPython pins shared with Strata's offline Terminal bundle.
PBS_RELEASE = "20261009"
PYTHON_VERSION = "3.12.15"
PBS_BASE = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_RELEASE}/"
PYTHON_PINS = {
    "linux-x64-el8": {
        "target": "linux-x86_64",
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-x86_64-unknown-linux-gnu-install_only.tar.gz",
        "sha256": "5864001bf969db329fadc2b654c4878c6027d170c6bd77e28f88666260bcaf63",
    },
    "linux-arm64-el8": {
        "target": "linux-aarch64",
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-aarch64-unknown-linux-gnu-install_only.tar.gz",
        "sha256": "b342ccfb577fda349d0237c98b24848234ca767c10f034628a5ff9fc858d662f",
    },
}

EXECUTABLES = ("basalt", "basalt-bench", "basalt-vision")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("pyproject.toml", "uv.lock", "data/flags.toml", "LICENSE",
         "THIRD_PARTY_LICENSES", "README.md")
TREES = ("serve", "data/profiles", "data/draft-vocab", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}
SKIP_SUFFIXES = (".pyc",)
SYSTEM_PREFIXES = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")
TOOLSET_LIB64 = "/opt/rh/gcc-toolset-14/root/usr/lib64"
# Libraries the base OS provides even on a minimal EL8 install.
SYSTEM_LIBS = """linux-vdso.so.1
ld-linux-x86-64.so.2
ld-linux-aarch64.so.1
libc.so.6
libm.so.6
libdl.so.2
libpthread.so.0
librt.so.1
libutil.so.1
libresolv.so.2
libgcc_s.so.1
libz.so.1
libstdc++.so.6
libgomp.so.1
libatomic.so.1
libnss_files.so.2
libnss_dns.so.2
"""

LAUNCHER = """#!/bin/sh
# The engine resolves <install root>/.venv/bin/python; keep this relocatable.
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname "$(dirname "$here")")
exec "$root/python/bin/python3" "$@"
"""

DEPLOY = """Basalt - CentOS 8 / EL8 (glibc 2.28) build
=============================================

This archive is a normal Basalt release tree plus its own CUDA/C++ runtimes and
a private CPython. It needs no toolkit, no pip access and no system Python on
the target host.

TARGET PREREQUISITES
  * x86-64 with AVX2 (linux-x64-el8) or Armv8.2-a with dotprod (linux-arm64-el8),
    glibc >= 2.28 (CentOS 8, RHEL 8, AlmaLinux 8, UOS V20 1070, Kylin V10).
  * an NVIDIA Blackwell GPU, compute capability 12.0, and the official stable
    driver of the R580 branch or newer. The driver supplies libcuda.so.1; do
    not bundle it and do not install a CUDA Toolkit on the host.
  * FFmpeg runtime libraries only if image or video input is used.

INSTALL
  tar -xzf basalt-*-el8.tar.gz
  cd basalt-*-el8
  python/bin/python3 verify-el8.py .   # needs binutils (readelf, objdump)
  bin/basalt --version
  bin/basalt serve --config basalt_config.json

The server finds .venv/bin/python at the archive root. That is a small launcher
for python/bin/python3; CPython 3.12 and every wheel from requirements.txt are
inside the archive. Nothing is downloaded at run time.

WHAT IS BUNDLED
  bin/      the three release executables, with an $ORIGIN/../lib rpath
  lib/      cudart, cuBLAS, libstdc++ and libgomp from the EL8 build
  python/   standalone CPython 3.12.15 with numpy, jinja2, regex, pyyaml,
            tqdm, pillow, pypdf and psutil installed
  BUILD.json records the toolchain, CUDA version, GPU architecture and commit.

No model weights are included. Fetch a pack as described in README.md, then
follow the configuration example there.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, text=True, **kwargs)


def version_tag(tag: str) -> str:
    text = (REPO / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"project\(basalt VERSION (\S+)", text)
    if not match:
        sys.exit("stage_el8: no project(basalt VERSION ...) in CMakeLists.txt")
    version = match.group(1)
    if not re.fullmatch(rf"v{re.escape(version)}(-[0-9A-Za-z.]+)?", tag):
        sys.exit(f"stage_el8: tag {tag!r} does not match CMake version {version}")
    return version


def fetch_python(target: str, cache: Path) -> Path:
    pin = PYTHON_PINS[target]
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / pin["file"].replace("+", "_")
    if not archive.exists():
        url = PBS_BASE + pin["file"].replace("+", "%2B")
        print(f"fetching {url}")
        part = archive.with_suffix(archive.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(archive)
    got = sha256(archive)
    if got != pin["sha256"]:
        sys.exit(f"stage_el8: CPython digest {got} != pin {pin['sha256']}")
    return archive


def project_dependencies() -> list[str]:
    with (REPO / "pyproject.toml").open("rb") as fh:
        project = tomllib.load(fh)
    dependencies = project.get("project", {}).get("dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        sys.exit("stage_el8: pyproject.toml has no project.dependencies")
    if not all(isinstance(dependency, str) for dependency in dependencies):
        sys.exit("stage_el8: pyproject.toml project.dependencies must contain strings")
    return dependencies


def copy_payload(out: Path) -> list[Path]:
    for name in EXECUTABLES:
        src = REPO / "bin" / name
        if not src.is_file():
            sys.exit(f"stage_el8: {src} is missing; build first")
        dest = out / "bin" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        dest.chmod(0o755)
    for rel in FILES + TOOLS:
        src = REPO / rel
        if not src.is_file():
            sys.exit(f"stage_el8: {src} is missing")
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    for tree in TREES:
        base = REPO / tree
        if not base.is_dir():
            sys.exit(f"stage_el8: {base} is missing")
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix in SKIP_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in path.relative_to(base).parts[:-1]):
                continue
            dest = out / path.relative_to(REPO)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    (out / "requirements.txt").write_text(
        "\n".join(project_dependencies()) + "\n",
        encoding="utf-8",
    )
    return [out / "bin" / name for name in EXECUTABLES]


def ldd(path: Path, libdir: Path) -> list[tuple[str, str]]:
    # A bundled library's own dependencies may sit next to it. ldd does not
    # inherit the executable's rpath, so point it at the staging lib directory.
    env = {**os.environ, "LD_LIBRARY_PATH": str(libdir)}
    proc = subprocess.run(["ldd", str(path)], capture_output=True, text=True, env=env)
    if proc.returncode:
        return []
    found = []
    for line in proc.stdout.splitlines():
        m = re.match(r"\s*(\S+)\s+=>\s+(\S+)\s+\(0x", line)
        if m:
            found.append((m.group(1), m.group(2)))
    return found


def copy_lib(path: Path, libdir: Path) -> Path:
    real = path.resolve()
    dest = libdir / real.name
    if not dest.exists():
        shutil.copy2(real, dest)
    # Keep every symlink name in the chain, so DT_NEEDED sonames resolve.
    names = {path.name, real.name}
    cur = path
    while cur.is_symlink():
        target = Path(os.readlink(cur))
        cur = target if target.is_absolute() else cur.parent / target
        names.add(cur.name)
    for name in names:
        link = libdir / name
        if name != real.name and not link.exists() and not link.is_symlink():
            link.symlink_to(real.name)
    return dest


def collect_libs(binaries: list[Path], cuda_home: Path, libdir: Path) -> list[str]:
    queue = [str(p) for p in binaries]
    seen: set[str] = set()
    while queue:
        item = queue.pop()
        real = str(Path(item).resolve())
        if real in seen:
            continue
        seen.add(real)
        for soname, path in ldd(Path(item), libdir):
            if soname.startswith(("libcuda.so", "libnvidia-", "linux-vdso")):
                continue
            resolved = Path(path)
            text = str(resolved)
            if any(text.startswith(prefix) for prefix in SYSTEM_PREFIXES):
                continue
            if text.startswith(TOOLSET_LIB64) and not soname.startswith(("libstdc++", "libgomp")):
                continue
            if str(cuda_home / "lib64" / "stubs") in text:
                continue
            copied = copy_lib(resolved, libdir)
            queue.append(str(copied))
    # libcublasLt is loaded by name at run time, so it is absent from ldd.
    for pattern in ("libcublasLt.so*", "libcudart.so*", "libcublas.so*"):
        for path in sorted((cuda_home / "lib64").glob(pattern)):
            copy_lib(path, libdir)
    # The host's libstdc++ can be older than the compiler's (UOS/Kylin), so
    # ship the runtime the binaries were built against.
    for pattern in ("libstdc++.so.6*", "libgomp.so.1*"):
        candidates = [Path(TOOLSET_LIB64) / pattern, Path("/usr/lib64") / pattern]
        for group in candidates:
            matches = sorted(group.parent.glob(group.name))
            if matches:
                for path in matches:
                    copy_lib(path, libdir)
                break
    return sorted(p.name for p in libdir.iterdir() if p.is_file() or p.is_symlink())


def install_python(out: Path, archive: Path) -> None:
    # pip runs with cwd=out; relative interpreter paths would resolve twice.
    out = out.resolve()
    pyroot = out / "python"
    pyroot.mkdir(parents=True, exist_ok=True)
    # The standalone archive already carries its top-level python/ directory.
    run(["tar", "-xzf", str(archive), "-C", str(out)])
    py = pyroot / "bin" / "python3"
    if not py.is_file():
        sys.exit(f"stage_el8: {py} is missing from the standalone CPython archive")
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PIP_NO_CACHE_DIR": "1"}
    if run([str(py), "-m", "pip", "--version"], capture_output=True, env=env).returncode:
        run([str(py), "-m", "ensurepip"], env=env)
    run([str(py), "-m", "pip", "install", "--only-binary=:all:",
         "-r", str(out / "requirements.txt")], cwd=out, env=env)
    # pip's console scripts have a build-time absolute shebang. They are not
    # used by the server and would break after extraction.
    for script in (pyroot / "bin").glob("pip*"):
        if script.is_file() or script.is_symlink():
            script.unlink()
    venv_bin = out / ".venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    launcher = venv_bin / "python"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    launcher.chmod(0o755)
    alias = venv_bin / "python3"
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to("python")


def write_metadata(out: Path, args: argparse.Namespace, libs: list[str], version: str) -> None:
    cuda_full = subprocess.run([str(Path(args.cuda_home) / "bin" / "nvcc"), "--version"],
                               check=True, text=True, capture_output=True).stdout
    m = re.search(r"release (\d+\.\d+)", cuda_full)
    cuda = m.group(1) if m else "unknown"
    commit = os.environ.get("GITHUB_SHA", "")
    if not commit and (REPO / ".git").exists():
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                check=True, text=True, capture_output=True).stdout.strip()
    data = {
        "version": version,
        "tag": args.tag,
        "source": "GitHub Actions / build-el8.yml",
        "platform": args.target,
        "backend": "cuda",
        "cuda": cuda,
        "cuda_architectures": "120",
        "glibc_max": "2.28",
        "min_driver": "580.95.05",
        "python": f"{PYTHON_VERSION} (python-build-standalone {PBS_RELEASE})",
        "bundled_libraries": libs,
        "commit": commit,
    }
    (out / "BUILD.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (out / "SYSTEM-LIBS.txt").write_text(SYSTEM_LIBS, encoding="utf-8")
    (out / "DEPLOY.txt").write_text(DEPLOY, encoding="utf-8")
    verify = Path(__file__).with_name("verify_el8.py")
    shutil.copy2(verify, out / "verify-el8.py")
    (out / "verify-el8.py").chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=sorted(PYTHON_PINS), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuda-home", type=Path, required=True)
    ap.add_argument("--python-cache", type=Path, default=Path("/tmp/basalt-el8-python"))
    args = ap.parse_args()
    version = version_tag(args.tag)
    # The engine writes its executables to <repo>/bin for every generator.
    if args.out.exists():
        sys.exit(f"stage_el8: {args.out} already exists")
    args.out.mkdir(parents=True)
    binaries = copy_payload(args.out)
    libdir = args.out / "lib"
    libdir.mkdir()
    libs = collect_libs(binaries, args.cuda_home, libdir)
    install_python(args.out, fetch_python(args.target, args.python_cache))
    write_metadata(args.out, args, libs, version)
    print(f"staged {args.out} ({len(libs)} bundled libraries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
