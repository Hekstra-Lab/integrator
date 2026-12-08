#!/usr/bin/env bash
# Install the datsimx simulation stack (cctbx + dxtbx, easyBragg's simtbx built with or without CUDA, datsimx, nanoBragg-noise) into one conda env.
#
# Reproduces the Cannon env `simtbx` that rendered paper_full/mos010 (scripts/sim_truth/simulate.sbatch),
# on any Linux or macOS machine with git and a conda frontend (micromamba, mamba or conda):
#
#   conda-forge: python 3.9, cctbx-base, dxtbx, libboost-devel, libboost-python-devel, cmake,
#                scipy, h5py, hdf5plugin, pandas, msgpack-python, joblib, tqdm
#   easyBragg    github.com/pixel-modelers/easyBragg (+ submodules simtbx_project, simtbx_boost, eigen),
#                pip install -e, then its CMake build of simtbx_{nanoBragg,diffBragg,gpu}_ext
#   datsimx      github.com/pixel-modelers/datsimx, pip install -e  (datsimx.sim, datsimx.jittsim)
#   nanoBragg-noise  PyPI (braggaddnoise)
#
# Usage:
#   bash install_datsimx.sh [--gpu | --cpu | --auto] [options]
#
#   --gpu                 build the CUDA kernels; fail if nvcc cannot be found or the built module lacks them
#   --cpu                 CPU-only build (the only choice on macOS)
#   --auto                (default) --gpu when nvcc is found, else --cpu
#   --name NAME           conda env name (default datsimx)
#   --prefix PATH         conda env prefix instead of a name
#   --src DIR             where easyBragg/ and datsimx/ are cloned (default ./datsimx_src)
#   --python VER          python version (default 3.9, the tested one)
#   --cuda-home PATH      CUDA toolkit root (default: from `which nvcc`, then $CUDA_HOME, then /usr/local/cuda)
#   --cuda-module NAME    `module load NAME` first (Lmod/Environment Modules sites, e.g. cuda/12.9.1-fasrc01 on Cannon)
#   --cuda-from-conda     install nvcc + cudart from conda-forge into the env (no system CUDA needed)
#   --conda-compilers     install conda-forge's C/C++ compilers into the env (default: the system c++ if present)
#   --easybragg-ref REF   git ref (default 4c45fab, as on Cannon; "HEAD" for upstream's latest)
#   --datsimx-ref REF     git ref (default b960044, as on Cannon)
#   --reuse-env           install into an existing env instead of refusing
#   --jobs N              parallel build jobs (default: number of cores)
#   -h | --help
#
# CUDA notes (from building on Cannon, 2026-11-19):
#   - the toolkit must be one the GPU driver supports and whose nvcc accepts the host compiler
#     (CUDA 12.9 was used; nvidia-smi prints the newest CUDA the driver supports);
#   - CMake 4 rejects easyBragg's cmake_minimum_required(3.2); -DCMAKE_POLICY_VERSION_MINIMUM=3.5 is passed;
#   - a stale build dir with CUDAToolkit_NVCC_EXECUTABLE-NOTFOUND cached gives a silent CPU-only build,
#     so build_ext/ is always reconfigured from scratch and the result is checked for
#     nanoBragg.add_nanoBragg_spots_cuda;
#   - jobs that import simtbx need the same CUDA runtime on LD_LIBRARY_PATH: source the
#     datsimx_env.sh this script writes next to the sources.
set -euo pipefail

MODE=auto
ENV_NAME=datsimx
ENV_PREFIX=""
SRC="$PWD/datsimx_src"
PYVER=3.9
CUDA_HOME_ARG=""
CUDA_MODULE=""
CUDA_FROM_CONDA=0
CONDA_COMPILERS=0
EASYBRAGG_REF=4c45fab
DATSIMX_REF=b960044
REUSE_ENV=0
JOBS=$( (nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 4)

die() { echo "install_datsimx: $*" >&2; exit 1; }
say() { echo "== $*"; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) MODE=gpu ;;
    --cpu) MODE=cpu ;;
    --auto) MODE=auto ;;
    --name) ENV_NAME="$2"; shift ;;
    --prefix) ENV_PREFIX="$2"; shift ;;
    --src) SRC="$2"; shift ;;
    --python) PYVER="$2"; shift ;;
    --cuda-home) CUDA_HOME_ARG="$2"; shift ;;
    --cuda-module) CUDA_MODULE="$2"; shift ;;
    --cuda-from-conda) CUDA_FROM_CONDA=1 ;;
    --conda-compilers) CONDA_COMPILERS=1 ;;
    --easybragg-ref) EASYBRAGG_REF="$2"; shift ;;
    --datsimx-ref) DATSIMX_REF="$2"; shift ;;
    --reuse-env) REUSE_ENV=1 ;;
    --jobs) JOBS="$2"; shift ;;
    -h|--help) usage ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
  shift
done
mkdir -p "$SRC"; SRC=$(cd "$SRC" && pwd)
command -v git >/dev/null || die "git is required"

# ---- conda frontend --------------------------------------------------------
FRONT=""
for f in micromamba mamba conda; do command -v "$f" >/dev/null && { FRONT=$f; break; }; done
[[ -n "$FRONT" ]] || die "no micromamba, mamba or conda on PATH; install micromamba: https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html"
say "conda frontend: $(command -v $FRONT)"
if [[ -n "$ENV_PREFIX" ]]; then TARGET=(-p "$ENV_PREFIX"); else TARGET=(-n "$ENV_NAME"); fi
conda_install() {  # conda_install create|install pkgs...
  local verb=$1; shift
  if [[ $FRONT == micromamba ]]; then "$FRONT" "$verb" -y "${TARGET[@]}" -c conda-forge "$@"
  else "$FRONT" "$verb" -y "${TARGET[@]}" -c conda-forge --override-channels "$@"; fi
}

# ---- CPU or GPU -------------------------------------------------------------
if [[ -n "$CUDA_MODULE" ]]; then
  type module >/dev/null 2>&1 || { [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh; } || true
  type module >/dev/null 2>&1 || die "--cuda-module given but no 'module' command"
  say "module load $CUDA_MODULE"; module load "$CUDA_MODULE"
fi
if [[ "$(uname)" == Darwin && $MODE == gpu ]]; then die "CUDA is not available on macOS; use --cpu"; fi
[[ "$(uname)" == Darwin ]] && MODE=cpu
find_cuda_home() {
  if [[ -n "$CUDA_HOME_ARG" ]]; then echo "$CUDA_HOME_ARG"
  elif command -v nvcc >/dev/null; then dirname "$(dirname "$(command -v nvcc)")"
  elif [[ -n "${CUDA_HOME:-}" ]]; then echo "$CUDA_HOME"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then echo /usr/local/cuda
  fi
}
CUDA_ROOT=""
if [[ $MODE != cpu && $CUDA_FROM_CONDA == 0 ]]; then
  CUDA_ROOT=$(find_cuda_home || true)
  if [[ -z "$CUDA_ROOT" || ! -x "$CUDA_ROOT/bin/nvcc" ]]; then
    [[ $MODE == gpu ]] && die "--gpu but no nvcc found; give --cuda-home, --cuda-module or --cuda-from-conda"
    say "no nvcc found: CPU-only build"; MODE=cpu; CUDA_ROOT=""
  else
    MODE=gpu
  fi
elif [[ $MODE != cpu ]]; then
  MODE=gpu
fi
say "build: $MODE${CUDA_ROOT:+ (CUDA at $CUDA_ROOT, $("$CUDA_ROOT/bin/nvcc" --version | grep -o 'release [0-9.]*'))}"
command -v nvidia-smi >/dev/null && [[ $MODE == gpu ]] && \
  say "driver: $(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' || echo 'no GPU visible on this node (fine for building)')"

# ---- the env ----------------------------------------------------------------
PKGS=("python=$PYVER" pip cctbx-base dxtbx libboost-devel libboost-python-devel cmake make
      scipy h5py hdf5plugin pandas msgpack-python joblib tqdm)
if [[ $CONDA_COMPILERS == 1 ]] || ! command -v c++ >/dev/null; then PKGS+=(cxx-compiler c-compiler); CONDA_COMPILERS=1; fi
[[ $MODE == gpu && $CUDA_FROM_CONDA == 1 ]] && PKGS+=(cuda-nvcc cuda-cudart-dev "cuda-version>=12,<13")
if "$FRONT" run "${TARGET[@]}" true >/dev/null 2>&1; then
  [[ $REUSE_ENV == 1 ]] || die "env ${TARGET[*]} exists; pass --reuse-env to install into it, or choose another --name/--prefix"
  say "installing into existing env ${TARGET[*]}"; conda_install install "${PKGS[@]}"
else
  say "creating env ${TARGET[*]}"; conda_install create "${PKGS[@]}"
fi
PREFIX=$("$FRONT" run "${TARGET[@]}" python -c 'import sys; print(sys.prefix)')
PY="$PREFIX/bin/python"
[[ -x "$PY" ]] || die "env python not found at $PY"
# easyBragg's CMakeLists calls `python` and reads $CONDA_PREFIX, so act as an activated env
export CONDA_PREFIX="$PREFIX" PATH="$PREFIX/bin:$PATH"
if [[ $CONDA_COMPILERS == 1 && "$(uname)" == Linux ]]; then
  export CC="$PREFIX/bin/x86_64-conda-linux-gnu-cc" CXX="$PREFIX/bin/x86_64-conda-linux-gnu-c++"
  [[ -x "$CXX" ]] || { export CC="$(ls "$PREFIX"/bin/*-linux-gnu-cc | head -1)" CXX="$(ls "$PREFIX"/bin/*-linux-gnu-c++ | head -1)"; }
fi
[[ $MODE == gpu && $CUDA_FROM_CONDA == 1 ]] && CUDA_ROOT="$PREFIX"
say "env: $PREFIX ($("$PY" --version))"

# ---- sources ----------------------------------------------------------------
clone() {  # clone URL DIR REF
  local url=$1 dir=$2 ref=$3
  if [[ -d "$dir/.git" ]]; then
    say "$dir exists; using it as is (at $(git -C "$dir" rev-parse --short HEAD))"
  else
    git clone "$url" "$dir"
    [[ "$ref" == HEAD ]] || git -C "$dir" checkout -q "$ref"
  fi
  git -C "$dir" submodule update --init --recursive
}
clone https://github.com/pixel-modelers/easyBragg.git "$SRC/easyBragg" "$EASYBRAGG_REF"
clone https://github.com/pixel-modelers/datsimx.git "$SRC/datsimx" "$DATSIMX_REF"

# ---- easyBragg: python package, then the extension modules -------------------
say "pip install -e easyBragg"
"$PY" -m pip install --no-deps -e "$SRC/easyBragg"
cd "$SRC/easyBragg"
rm -rf build_ext   # build artifacts only; a cached NOTFOUND nvcc silently gives a CPU build
CMAKE_ARGS=(-S . -B build_ext -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DPython_EXECUTABLE="$PY")
# macOS: build for the env python's architecture; a shell running under Rosetta otherwise makes
# CMake target x86_64 and an arm64 python cannot load the result
[[ "$(uname)" == Darwin ]] && CMAKE_ARGS+=(-DCMAKE_OSX_ARCHITECTURES="$("$PY" -c 'import platform; print(platform.machine())')")
if [[ $MODE == gpu ]]; then
  CMAKE_ARGS+=(-DCUDAToolkit_ROOT="$CUDA_ROOT" -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc")
  [[ -n "${CXX:-}" ]] && CMAKE_ARGS+=(-DCMAKE_CUDA_HOST_COMPILER="$CXX")
  export CUDA_HOME="$CUDA_ROOT" CUDA_PATH="$CUDA_ROOT"
  export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
else
  CMAKE_ARGS+=(-DNOCUDA=1)
fi
say "cmake ${CMAKE_ARGS[*]}"
cmake "${CMAKE_ARGS[@]}" | tee build_ext.configure.log | grep '^>>' || true
if [[ $MODE == gpu ]] && ! grep -q 'CUDART library found' build_ext.configure.log; then
  die "CMake did not enable CUDA (see $SRC/easyBragg/build_ext.configure.log)"
fi
cmake --build build_ext -j "$JOBS"
cmake --install build_ext   # copies simtbx_*_ext.so into easyBragg/ext and the env's site-packages

# ---- datsimx and the noise tool ---------------------------------------------
say "pip install -e datsimx, nanoBragg-noise"
"$PY" -m pip install --no-deps -e "$SRC/datsimx"
"$PY" -m pip install nanoBragg-noise

# ---- env script for jobs ----------------------------------------------------
ENVSH="$SRC/datsimx_env.sh"
{
  echo "# source this before running datsimx (written by install_datsimx.sh on $(date +%F))"
  [[ -n "$CUDA_MODULE" ]] && echo "module load $CUDA_MODULE"
  echo "export PATH=\"$PREFIX/bin:\$PATH\" CONDA_PREFIX=\"$PREFIX\""
  echo "export HDF5_USE_FILE_LOCKING=FALSE"
  if [[ $MODE == gpu ]]; then
    echo "export CUDA_HOME=\"$CUDA_ROOT\" CUDA_PATH=\"$CUDA_ROOT\""
    echo "export LD_LIBRARY_PATH=\"$CUDA_ROOT/lib64:$CUDA_ROOT/lib:\${LD_LIBRARY_PATH:-}\""
  fi
} > "$ENVSH"

# ---- checks -------------------------------------------------------------------
say "checks"
"$PY" - "$MODE" <<'PY'
import sys
mode = sys.argv[1]
from simtbx.nanoBragg import nanoBragg
import simtbx.diffBragg.utils, datsimx.mx_simulate, add_noise_tool.main, dxtbx, cctbx, scipy, h5py  # noqa: F401
has_cuda = hasattr(nanoBragg, "add_nanoBragg_spots_cuda")
print(f"simtbx imports; CUDA kernels compiled: {has_cuda}")
if mode == "gpu" and not has_cuda:
    sys.exit("GPU build requested but nanoBragg has no add_nanoBragg_spots_cuda: the build fell back to CPU")
PY
datsimx.sim --help >/dev/null && say "datsimx.sim runs"
braggaddnoise --help >/dev/null 2>&1 && say "braggaddnoise runs"
TST="$SRC/easyBragg/simtbx_project/simtbx/nanoBragg/tst_gauss_argchk.py"
if [[ $MODE == gpu && -f "$TST" ]] && nvidia-smi -L >/dev/null 2>&1; then
  say "GPU test: tst_gauss_argchk.py GPU"; (cd "$SRC" && "$PY" "$TST" GPU) && say "GPU test passed"
elif [[ $MODE == gpu ]]; then
  say "no GPU on this node: run '$PY $TST GPU' on a GPU node to test the kernels"
fi

# ---- record --------------------------------------------------------------------
{
  echo "date: $(date -u +%FT%TZ)"; echo "host: $(hostname)"; echo "build: $MODE"; echo "env: $PREFIX"
  echo "easyBragg: $(git -C "$SRC/easyBragg" rev-parse HEAD)"
  git -C "$SRC/easyBragg" submodule status | sed 's/^/  /'
  echo "datsimx: $(git -C "$SRC/datsimx" rev-parse HEAD)"
  [[ $MODE == gpu ]] && echo "cuda: $CUDA_ROOT $("$CUDA_ROOT/bin/nvcc" --version | grep -o 'release [0-9.]*')"
  "$PY" -m pip list 2>/dev/null | grep -i -E '^(cctbx|dxtbx|simtbx|datsimx|nanobragg|numpy|scipy|h5py) '
} > "$SRC/install_manifest.txt"
say "done. Before running datsimx: source $ENVSH   (record: $SRC/install_manifest.txt)"
