#!/usr/bin/env bash
# Переносимая CPU-сборка llama.cpp (llama-server + llama-bench).
# AVX2/FMA/F16C включены явно, GGML_NATIVE=OFF: НЕ -march=native, иначе на
# чужом железе «Illegal instruction». Используется и в Docker, и в WSL2.
#
#   bash scripts/build_llama.sh                 # → vendor/llama.cpp/build/bin/
#   LLAMA_DIR=/opt/llama.cpp bash scripts/build_llama.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${LLAMA_CPP_TAG:-$(grep -oP 'LLAMA_CPP_TAG = "\K[^"]+' src/config.py 2>/dev/null || echo b13132)}"
DIR="${LLAMA_DIR:-vendor/llama.cpp}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [ ! -d "$DIR/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$DIR"
fi
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build "$DIR/build" --config Release -j "$JOBS" --target llama-server llama-bench
ls -la "$DIR/build/bin/llama-server" "$DIR/build/bin/llama-bench"
"$DIR/build/bin/llama-server" --version || true
