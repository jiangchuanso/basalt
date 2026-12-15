# CentOS 8 / EL8 archives

The upstream release archives are built on Ubuntu 24.04 and need glibc 2.38.
These fork-only archives are built in an `almalinux:8` container and run on
hosts with glibc 2.28 or newer: CentOS 8, RHEL 8, AlmaLinux 8, UOS V20 1070 and
Kylin V10. They are attached to a release by the `Build Basalt EL8` workflow;
the standard `release` workflow skips tags ending in `-el8`.

## Build

Run the workflow from the Actions tab (`Build Basalt EL8`) with:

- `release_tag`: the tag to create or to attach to, for example `v0.6.2-el8`.
  Its version part must match `project(basalt VERSION ...)` in `CMakeLists.txt`.
- `ref`: the source ref, `main` by default.
- `allow_replace`: set to true only to re-upload assets of an existing release.

Both architectures build in parallel on native runners:

| Archive | Runner | CPU baseline | GPU |
| --- | --- | --- | --- |
| `basalt-<tag>-linux-x64-el8.tar.gz` | x86-64 | AVX2 | sm_120 |
| `basalt-<tag>-linux-arm64-el8.tar.gz` | aarch64 | Armv8.2-a with dotprod | sm_120 (discrete Blackwell) |

The build uses GCC Toolset 14, CUDA 13.0.2's official EL8 installer, CMake
3.31.6 and `-DCMAKE_CUDA_ARCHITECTURES=120`. No PTX is included, so the target
needs a compute capability 12.0 card. Each archive gets a `.sha256` sidecar.

## What is in an archive

The normal release layout (`bin/`, `serve/`, `tools/`, `data/`, `docs/`,
`pyproject.toml`, `uv.lock`, `data/flags.toml`, generated `requirements.txt`,
the licences) plus:

- `lib/`: cudart, cuBLAS, cuBLASLt, `libstdc++` and `libgomp` collected from the
  built binaries. The executables carry an `$ORIGIN/../lib` rpath, so the host
  needs no CUDA Toolkit and no newer C++ runtime.
- `python/`: standalone CPython 3.12.15, with every wheel from
  `requirements.txt` installed by that interpreter inside the EL8 container.
- `.venv/bin/python`: a relocatable launcher the engine uses for
  `basalt serve`. No system Python is involved.
- `BUILD.json`, `SYSTEM-LIBS.txt`, `DEPLOY.txt` and `verify-el8.py`.

Before packaging, `verify-el8.py` checks the glibc symbol versions, every
`DT_NEEDED` soname, the rpath, the bundled C++ symbol versions, the absence of
driver libraries, and an import probe of the bundled Python. The loader smoke
test uses CUDA's link stub for `libcuda.so.1`, which the real driver supplies.

## Deploy

```sh
tar -xzf basalt-v0.6.2-el8-linux-x64-el8.tar.gz
cd basalt-v0.6.2-el8-linux-x64-el8
python/bin/python3 verify-el8.py .    # binutils (readelf, objdump) required
bin/basalt --version
bin/basalt serve --config basalt_config.json
```

The host needs the R580 or newer NVIDIA driver, glibc 2.28 or newer, and
FFmpeg runtime libraries only when image or video input is used. Model packs
are downloaded as usual and are not part of the archive. See `DEPLOY.txt`
inside an archive for the full checklist.
