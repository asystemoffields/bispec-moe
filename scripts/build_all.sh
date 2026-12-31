#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_COMMIT="$(cat "${ROOT_DIR}/patches/LLAMA_CPP_COMMIT")"
JOBS="${JOBS:-$(nproc)}"

echo "==> [1/4] Building BiSPEC-MoE C++20/AVX-512/io_uring core library (libbispec.a)"
make -C "${ROOT_DIR}/src/bispec" -j"${JOBS}" all

echo "==> [2/4] Preparing upstream llama.cpp @ ${LLAMA_COMMIT}"
if [ ! -d "${ROOT_DIR}/llama.cpp/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "${ROOT_DIR}/llama.cpp"
    git -C "${ROOT_DIR}/llama.cpp" checkout "${LLAMA_COMMIT}"
    git -C "${ROOT_DIR}/llama.cpp" apply "${ROOT_DIR}/patches/llama.cpp-bispec.patch"
else
    echo "    llama.cpp/ already exists; skipping clone & patch."
fi

echo "==> [3/4] Building patched llama.cpp binaries (server, cli, speculative, perplexity, bench)"
cmake -S "${ROOT_DIR}/llama.cpp" -B "${ROOT_DIR}/llama.cpp/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DBISPEC_DIR="${ROOT_DIR}/src/bispec"
cmake --build "${ROOT_DIR}/llama.cpp/build" -j"${JOBS}" \
    --target llama-server llama-cli llama-speculative llama-perplexity llama-bench

echo "==> [4/4] Building CABP conversion & MTP compression tools"
make -C "${ROOT_DIR}/src/tools" -j"${JOBS}" all

echo ""
echo "Build complete!"
echo "  Core tests : make -C src/bispec test"
echo "  Launcher   : python3 bispec-host.py --help"
