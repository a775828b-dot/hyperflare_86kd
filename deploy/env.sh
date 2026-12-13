#!/usr/bin/env bash
# Isolated user-space toolchain environment for HyperFlare on tf500.
# Does NOT touch /data/xtier-env, /data/sglang-env, or system NVIDIA drivers.

export HYPERFLARE_ROOT="${HYPERFLARE_ROOT:-/data/hyperflare}"
export RUSTUP_HOME="${HYPERFLARE_ROOT}/rustup"
export CARGO_HOME="${HYPERFLARE_ROOT}/cargo"

# User-space CUDA 13.x toolkit (nvcc, headers, cupti, cudnn, nccl) inside the isolated venv
_HF_VENV_SITE="${HYPERFLARE_ROOT}/venv/lib/python3.12/site-packages"
if [ -d "${_HF_VENV_SITE}/nvidia/cu13" ]; then
  export CUDA_HOME="${CUDA_HOME:-${_HF_VENV_SITE}/nvidia/cu13}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
_HF_NV_LIBS=""
if [ -d "${_HF_VENV_SITE}/nvidia" ]; then
  _HF_NV_LIBS="$(find "${_HF_VENV_SITE}/nvidia" -maxdepth 3 -type d -name "lib" 2>/dev/null | paste -sd: - || true)"
fi

export PATH="${HYPERFLARE_ROOT}/bin:${HYPERFLARE_ROOT}/sysroot/usr/bin:${CARGO_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${_HF_NV_LIBS:+${_HF_NV_LIBS}:}${HYPERFLARE_ROOT}/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${_HF_NV_LIBS:+${_HF_NV_LIBS}:}${HYPERFLARE_ROOT}/sysroot/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="${HYPERFLARE_ROOT}/sysroot/usr/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
if [ -n "${CUDA_HOME:-}" ] && [ -d "${CUDA_HOME}/include" ]; then
  export CPATH="${CUDA_HOME}/include:${HYPERFLARE_ROOT}/sysroot/usr/include:${CPATH:-}"
else
  export CPATH="${HYPERFLARE_ROOT}/sysroot/usr/include:${CPATH:-}"
fi

# China-friendly mirrors for tf500
export RUSTUP_DIST_SERVER="${RUSTUP_DIST_SERVER:-https://rsproxy.cn}"
export RUSTUP_UPDATE_ROOT="${RUSTUP_UPDATE_ROOT:-https://rsproxy.cn/rustup}"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-${HYPERFLARE_ROOT}/cache}"
