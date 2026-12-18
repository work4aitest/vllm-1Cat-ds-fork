#!/bin/bash
# install-offline.sh — rebuild the gpu19 DeepSeek-V4.1-Flash-1017 engine from the
# offline bundle at /opt/dsv100-bundle, with no network access.
#
# Requires: the bundle tree (packages/, artifacts/, src/), a CUDA 12.8 toolkit,
# gcc-14, and the vendor trees under /opt/dsv100-engine/vendor.
#
# Phases: check | debs | python | venv | fcntl | wheel | libs | verify | all
set -uo pipefail

B=/opt/dsv100-bundle
E=/opt/dsv100-engine
M=/opt/dsv100-models
CUDA=/usr/local/cuda-12.8
UV=/opt/dsv100-tools/uv-x86_64-unknown-linux-gnu/uv
PYBASE=/opt/dsv100-tools/python/bin/python3.12
VENV=$E/.venv-pp2
TREE=e082b9540245

say() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'FATAL: %s\n' "$*" >&2; exit 1; }

phase_check() {
  say "check"
  [ -x "$CUDA/bin/nvcc" ] || die "no nvcc at $CUDA"
  "$CUDA/bin/nvcc" --version | tail -2
  [ -x "$UV" ] || die "no uv at $UV"
  [ -x "$PYBASE" ] || die "no python at $PYBASE"
  [ -f "$B/src/src-pp2-$TREE.tar.gz" ] || echo "WARN no $B/src/src-pp2-$TREE.tar.gz (phase src will be skipped)"
  for d in cutlass triton fa-src; do
    [ -d "$E/vendor/$d" ] || die "missing vendor/$d"
  done
  # FA's five SM70 patches are applied by hand: the SOURCE_DIR branch of the
  # cmake project skips PATCH_COMMAND, so a re-cloned tree would silently lose them.
  [ -f "$E/vendor/fa-src/csrc/flash_attn/src/flash_fwd_d256_splitd_sm70.cu" ] \
    || die "vendor/fa-src lacks the SM70 splitd kernel: re-apply the five patches"
  [ -f "$E/vendor/fa-src/csrc/flash_attn/src/flash_fwd_d256_gqa_arch_sm70.cu" ] \
    || die "vendor/fa-src lacks the SM70 gqa kernel"
  [ -d "$E/vendor/fa-src/csrc/cutlass" ] || die "vendor/fa-src/csrc/cutlass missing"
  git -C "$E/vendor/fa-src" ls-tree HEAD csrc/cutlass | grep -q 62750a2b75c802660e4894434dc55e839f322277 \
    || die "fa-src submodule cutlass is not pinned to 62750a2b"
  [ -d "$E/src-pp2" ] || die "missing src-pp2"
  ( cd "$E/src-pp2" && git add -A && T=$(git write-tree | cut -c1-12) \
      && [ "$T" = "$TREE" ] ) || die "src-pp2 tree is not $TREE"
  echo "check OK"
}

phase_debs() {
  say "debs"
  cd "$B/packages" || die "no $B/packages"
  sha256sum -c SHA256SUMS >/dev/null || die "deb checksums failed"
  sudo apt-get install -y --no-download ./*.deb || die "apt install failed"
}

phase_python() {
  say "python"
  [ -x "$PYBASE" ] && "$PYBASE" -V
}

phase_src() {
  say "src"
  [ -d "$E/src-pp2" ] && { echo "src-pp2 exists"; }
  [ -d "$E/vendor/cutlass" ] && [ -d "$E/vendor/triton" ] && [ -d "$E/vendor/fa-src" ] \
    && { echo "vendor exists"; return; }
  local a=$B/src
  [ -f "$a/src-pp2-$TREE.tar.gz" ] || die "no src-pp2 archive in $a"
  ( cd "$a" && sha256sum -c SHA256SUMS ) || die "source archive checksums failed"
  mkdir -p "$E"
  [ -d "$E/src-pp2" ] || tar -xzf "$a/src-pp2-$TREE.tar.gz" -C "$E"
  mkdir -p "$E/vendor"
  for v in cutlass triton fa-src; do
    [ -d "$E/vendor/$v" ] && continue
    tar -xzf "$a/vendor-$v.tar.gz" -C "$E/vendor" || die "vendor/$v extract failed"
  done
  # The FA build skips PATCH_COMMAND when VLLM_FLASH_ATTN_SRC_DIR is used, so the
  # archived tree must already carry the five SM70 patches; check will fail loudly
  # if it does not, rather than producing a silently slow or broken build.
  echo "src restored"
}

phase_venv() {
  say "venv"
  [ -d "$VENV" ] && { echo "venv exists"; return; }
  "$UV" venv --python "$PYBASE" "$VENV" || die "uv venv failed"
  # Offline: every wheel is already in the bundle's wheelhouse (198 wheels).
  # requirements-offline.txt pins all of them with == including the three
  # torch builds that pip freeze reports as URLs (torch @ https://...).
  "$UV" pip install --python "$VENV/bin/python" --no-index \
        --find-links "$B/wheelhouse" -r "$B/artifacts/requirements-offline.txt" \
    || die "offline dependency install failed"
}

# The CPython in /opt/dsv100-tools ships a builtin fcntl without the memfd
# sealing constants (F_ADD_SEALS / F_GET_SEALS / F_SEAL_*).
# vllm.utils.shared_host.SharedHostArena.create() reads them at call time, so
# the first Engram or packed-KV arena dies with AttributeError. sitecustomize
# loads in every interpreter start, including multiprocessing spawn children,
# and does not touch the engine source tree (its git tree hash must stay
# e082b9540245 for the archived source to remain reproducible).
phase_fcntl_fix() {
  say "fcntl seals"
  local sp=$VENV/lib/python3.12/site-packages
  [ -d "$sp" ] || die "no site-packages at $sp"
  if "$VENV/bin/python" -c 'import fcntl,sys; sys.exit(0 if hasattr(fcntl,"F_ADD_SEALS") else 1)'; then
    echo "fcntl already exposes F_ADD_SEALS; nothing to do"
    return
  fi
  cat > "$sp/sitecustomize.py" <<'PY'
import fcntl as _fcntl

_CONSTANTS = {
    "F_ADD_SEALS": 1033,
    "F_GET_SEALS": 1034,
    "F_SEAL_SEAL": 0x0001,
    "F_SEAL_SHRINK": 0x0002,
    "F_SEAL_GROW": 0x0004,
    "F_SEAL_WRITE": 0x0008,
    "F_SEAL_FUTURE_WRITE": 0x0010,
    "F_SEAL_EXEC": 0x0020,
}

for _name, _value in _CONSTANTS.items():
    if not hasattr(_fcntl, _name):
        setattr(_fcntl, _name, _value)
del _name, _value
PY
  "$VENV/bin/python" -c 'import fcntl,sys; sys.exit(0 if hasattr(fcntl,"F_ADD_SEALS") else 1)' \
    || die "sitecustomize did not restore F_ADD_SEALS"
  echo "sitecustomize installed"
}

phase_wheel() {
  say "wheel"
  local w
  w=$(ls "$B"/artifacts/wheel/1cat_vllm-*.whl 2>/dev/null | head -1)
  [ -n "$w" ] || die "no vLLM wheel in $B/artifacts/wheel"
  "$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall "$w" \
    || die "wheel install failed"
}

phase_libs() {
  say "libs"
  export CUDA_HOME=$CUDA
  export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH
  export CC=gcc-14 CXX=g++-14 TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70
  local D=$E/src-pp2/benchmarks/deepseek_v41
  for n in v41idx v41pidx v41prefmoe; do
    ( cd "$D/$n" && python build.py ) || die "$n build failed"
  done
  # v41prefmoe is loaded by PATH RELATIVE TO THE MODULE, not through an env var:
  # gguf_prefill_iq.py does Path(__file__).with_name('v41prefmoe.so') and raises
  # FileNotFoundError('Enabled prefill IQ requires ...') if it is absent. There is
  # no VLLM_V41_*PMOE_LIB to point elsewhere, and site-packages precedes src-pp2
  # on PYTHONPATH, so the .so must sit beside the installed module. Without this
  # copy the boot dies inside determine_available_memory with
  # "Worker failed with error 'Enabled prefill IQ requires .../v41prefmoe.so'".
  local Q=$VENV/lib/python3.12/site-packages/vllm/model_executor/layers/quantization
  cp "$D/v41prefmoe/build/v41prefmoe.so" "$Q/v41prefmoe.so" \
    || die "v41prefmoe.so copy into site-packages failed"
  # v41k is a torch C++ extension: build it HERE, on the serving host, against
  # this venv's torch. Do not copy a v41k.so from another machine.
  # Only the directory is created: a pre-made build/lock makes torch's file_baton
  # wait forever with no output and nvcc never starts.
  mkdir -p "$D/v41k/build" && rm -f "$D/v41k/build/lock"
  ( cd "$D/v41k" && python build.py ) || die "v41k build failed"
}

phase_verify() {
  say "verify"
  local fail=0
  # 1. The four libraries land where they are actually loaded from. v41idx and
  #    v41pidx are reached through absolute paths in rec.env, v41k through
  #    VLLM_V41K_LIB in env.sh; all three point into src-pp2. v41prefmoe has no
  #    env var — it is resolved next to the INSTALLED module, so the copy under
  #    site-packages is the one that matters. Checking src-pp2 for it (as this
  #    used to) passes while the boot fails.
  for f in "$E/src-pp2/benchmarks/deepseek_v41/v41idx/build/v41idx.so" \
           "$E/src-pp2/benchmarks/deepseek_v41/v41pidx/build/v41pidx.so" \
           "$E/src-pp2/benchmarks/deepseek_v41/v41k/build/v41k.so" \
           "$VENV/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/v41prefmoe.so"; do
    [ -f "$f" ] && echo "OK   $f" || { echo "MISS $f"; fail=1; }
  done

  # 2. sm_70 codegen only: CUDA 13 has no Volta, and an sm_80+ build would not load.
  for f in "$VENV"/lib/python3.12/site-packages/vllm/_C.abi3.so \
           "$VENV"/lib/python3.12/site-packages/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so; do
    [ -f "$f" ] || { echo "MISS $f"; fail=1; continue; }
    local n
    n=$("$CUDA/bin/cuobjdump" "$f" 2>/dev/null | grep -c "arch = sm_70")
    [ "$n" -gt 0 ] && echo "OK   sm_70 x$n  $(basename "$f")" \
                   || { echo "FAIL no sm_70 in $(basename "$f")"; fail=1; }
  done

  # 3. The import chain env.sh asserts, run from the directory it expects:
  #    site-packages before src-pp2, cwd outside src-pp2 (python -m puts cwd first).
  ( cd "$E/run-pp2" && \
    PYTHONPATH="$VENV/lib/python3.12/site-packages:$E/src-pp2:$E/run-pp2/tools" \
    "$VENV/bin/python" -c '
import vllm, vllm._C, vllm._C_gguf, vllm.vllm_flash_attn._vllm_fa2_C as fa2
assert vllm.__file__.startswith("'"$VENV"'"), vllm.__file__
print("OK   import chain", vllm.__version__)
' ) || { echo "FAIL import chain"; fail=1; }

  # 3a. v41prefmoe is not enough to have built: the module raises at IMPORT time
  #     if the .so is not beside it, and the op namespace only exists once
  #     load_library ran. Prove both through the installed module.
  ( cd "$E/run-pp2" && \
    PYTHONPATH="$VENV/lib/python3.12/site-packages:$E/src-pp2:$E/run-pp2/tools" \
    "$VENV/bin/python" -c '
import torch
from vllm.model_executor.layers.quantization import gguf_prefill_iq as p
assert p._library.is_file(), p._library
assert hasattr(torch.ops.v41prefmoe, "gemm"), "v41prefmoe.gemm not registered"
print("OK   prefill IQ lib + v41prefmoe.gemm")
' ) || { echo "FAIL prefill IQ lib (run: $0 libs)"; fail=1; }

  # 3b. memfd sealing must actually work, not merely expose the constant names:
  #     a sealed arena must report F_GET_SEALS == GROW|SHRINK|SEAL afterwards.
  ( cd "$E/run-pp2" && "$VENV/bin/python" -c '
import fcntl, os
required = (fcntl.F_SEAL_GROW, fcntl.F_SEAL_SHRINK, fcntl.F_SEAL_SEAL)
fd = os.memfd_create("verify", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
os.ftruncate(fd, 1 << 20)
fcntl.fcntl(fd, fcntl.F_ADD_SEALS, required[0] | required[1] | required[2])
got = fcntl.fcntl(fd, fcntl.F_GET_SEALS)
os.close(fd)
assert got & (required[0] | required[1]) == required[0] | required[1], got
print("OK   memfd sealing (F_GET_SEALS=%d)" % got)
' ) || { echo "FAIL memfd sealing (missing fcntl seals? run: $0 fcntl)"; fail=1; }

  # 4. Weights, if they are present.
  if [ -f "$M/SHA256SUMS.weights" ]; then
    ( cd "$M" && sha256sum -c SHA256SUMS.weights >/dev/null ) \
      && echo "OK   weights verified" || { echo "FAIL weights"; fail=1; }
  else
    echo "WARN no $M/SHA256SUMS.weights; weights not verified"
  fi

  # 5. The drafter folder is generated, never downloaded.
  [ -f "$M/dspark-v41/config.json" ] && echo "OK   dspark-v41 present" \
    || echo "WARN run: python -m benchmarks.deepseek_v41.prepare_dspark --model-root $M --destination $M/dspark-v41"

  return $fail
}

case "${1:-all}" in
  check) phase_check ;;
  debs) phase_debs ;;
  python) phase_python ;;
  src) phase_src ;;
  venv) phase_venv ;;
  fcntl) phase_fcntl_fix ;;
  wheel) phase_wheel ;;
  libs) phase_libs ;;
  verify) phase_verify ;;
  all)
    phase_check && phase_debs && phase_python && phase_src && phase_venv \
      && phase_fcntl_fix && phase_wheel && phase_libs && phase_verify
    ;;
  *) die "usage: $0 {check|debs|python|src|venv|fcntl|wheel|libs|verify|all}" ;;
esac
