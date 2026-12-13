#!/usr/bin/env bash
# Build llama-cpp-python with CUDA for the RTX 3060, using the CUDA compiler from pip
# (no system CUDA install). Downloads with curl, which resumes after dropped connections.
#
# Built from llama-cpp-python's main branch: the 0.3.38 release bundles a llama.cpp from
# before Qwen4 support (ggml-org/llama.cpp#33626, 3 Dec 2026) and can't read its tokenizer.
set -euo pipefail
LCP_COMMIT=c4efd1b38fdf97a6c6c132ae5fa8c80f6bfbd400       # llama-cpp-python main, 6 Dec 2026
LLAMA_COMMIT=56354d960f6da37d0de1d52f3cc5254b24298423     # the llama.cpp it vendors
W=~/wheels; mkdir -p "$W"; cd "$W"

fetch() {  # fetch NAME [VERSION] [sdist]: download a wheel (or sdist) from PyPI, resuming until complete
  local url meta="$W/.meta-$1.json"
  until curl -s -f -A "pkg-fetch/0.1" --max-time 60 -o "$meta" "https://pypi.org/pypi/$1/${2:+$2/}json" \
        && python3 -c "import json; json.load(open('$meta'))" 2>/dev/null; do sleep 3; done
  url=$(python3 -c "
import json, sys
files = json.load(sys.stdin)['urls']
want = 'sdist' if '${3:-}' == 'sdist' else 'bdist_wheel'
ok = [f for f in files if f['packagetype'] == want and (want == 'sdist' or 'none-any' in f['filename']
      or ('manylinux' in f['filename'] and 'x86_64' in f['filename'] and ('abi3' in f['filename'] or 'py3-none' in f['filename'] or 'cp314' in f['filename'])))]
print(ok[0]['url'], ok[0]['size'])" < "$meta")
  set -- $url; local f; f=$(basename "$1")
  until [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$2" ]; do curl -s -L -C - -A "pkg-fetch/0.1" --max-time 300 -o "$f" "$1" || sleep 3; done
  echo "have $f"
}

fetch nvidia-cuda-nvcc 13.2.86
fetch nvidia-nvvm 13.2.86; fetch nvidia-cuda-crt 13.2.86; fetch nvidia-nvml-dev 13.2.86
fetch cmake; fetch ninja; fetch scikit-build-core; fetch pathspec; fetch packaging; fetch diskcache
github() {  # github OWNER/REPO COMMIT: download a source tarball, resuming until it's a valid archive
  local f="$W/${1#*/}-$2.tar.gz"
  until tar -tzf "$f" >/dev/null 2>&1; do
    curl -s -L -A "pkg-fetch/0.1" --max-time 600 -o "$f" "https://codeload.github.com/$1/tar.gz/$2" || sleep 3
  done
  echo "have $(basename "$f")"
}
github abetlen/llama-cpp-python $LCP_COMMIT
github ggml-org/llama.cpp $LLAMA_COMMIT
SRC="$W/llama-cpp-python-src"; rm -rf "$SRC"; mkdir -p "$SRC"
tar -xzf "$W/llama-cpp-python-$LCP_COMMIT.tar.gz" -C "$SRC" --strip-components=1
rm -rf "$SRC/vendor/llama.cpp"; mkdir -p "$SRC/vendor/llama.cpp"
tar -xzf "$W/llama.cpp-$LLAMA_COMMIT.tar.gz" -C "$SRC/vendor/llama.cpp" --strip-components=1
pip install -q --no-index --find-links "$W" "nvidia-cuda-nvcc==13.2.86" "nvidia-nvvm==13.2.86" "nvidia-cuda-crt==13.2.86" "nvidia-nvml-dev==13.2.86" cmake ninja scikit-build-core diskcache

# Make pip's CUDA look like a normal toolkit folder for CMake.
NV=$(python -c "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13'))")
cd "$NV/lib"; for l in cudart cublas cublasLt; do [ -e lib$l.so ] || ln -s lib$l.so.13 lib$l.so; done
[ -e "$NV/lib64" ] || ln -s lib "$NV/lib64"
ls /usr/lib/wsl/lib/libcuda.so* >/dev/null && [ -e "$NV/lib/libcuda.so" ] || ln -sf /usr/lib/wsl/lib/libcuda.so.1 "$NV/lib/libcuda.so"
export CUDA_PATH=$NV CUDA_HOME=$NV CUDACXX=$NV/bin/nvcc PATH=$NV/bin:$PATH
export LIBRARY_PATH=$NV/lib:/usr/lib/wsl/lib:${LIBRARY_PATH:-} LD_LIBRARY_PATH=$NV/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
nvcc --version | tail -1
echo "building llama-cpp-python ${LCP_COMMIT:0:9} (llama.cpp ${LLAMA_COMMIT:0:9}) with CUDA (~10 min)..."
LOG="$W/build.log"
if ! CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86 -DCUDAToolkit_ROOT=$NV" CMAKE_BUILD_PARALLEL_LEVEL=8 \
  pip install --no-index --find-links "$W" --no-build-isolation --no-cache-dir --force-reinstall --no-deps -v "$SRC" > "$LOG" 2>&1; then
  echo "build failed; errors from $LOG:"
  grep -n -i -E "error|fatal|undefined reference|No such file|not found" "$LOG" | grep -v -E "^\S+:\s+\[[0-9]+/[0-9]+\]|-Werror|Wno-error" | cut -c1-400 | head -30
  exit 1
fi
grep -E "Successfully" "$LOG"
python -c "import llama_cpp; print('llama_cpp', llama_cpp.__version__, 'GPU offload:', llama_cpp.llama_supports_gpu_offload())"
