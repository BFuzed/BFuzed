#!/bin/sh
# Builds BFuzed on Linux: build/bfuzed (the server with its interface, and the terminal) and build/bfuzed-engine (the engine).
# It needs GCC 13 or newer, CMake 3.24 or newer and Ninja; the engine also CUDA 13.1 (NVCC=<path of nvcc>, when it is not in /usr/local/cuda).
# More options for CMake: BFUZED_CMAKE.
#   build.sh             both
#   build.sh server      bfuzed alone: no CUDA needed, half a minute
#   build.sh engine      bfuzed-engine alone
set -e
cd "$(dirname "$0")"
server() {
    cmake -S engine -B build/server -G Ninja -DCMAKE_BUILD_TYPE=Release -DBFUZED_ENGINE=OFF ${BFUZED_CMAKE:-}
    cmake --build build/server --target bfuzed
    cp build/server/bfuzed build/bfuzed
    echo "Built: $(pwd)/build/bfuzed"
}
engine() {
    cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="${NVCC:-/usr/local/cuda/bin/nvcc}" ${BFUZED_CMAKE:-}
    cmake --build build/engine --target bfuzed-engine
    cp build/engine/bfuzed-engine build/bfuzed-engine
    echo "Built: $(pwd)/build/bfuzed-engine"
}
case "${1:-all}" in
    all) server; engine ;;
    server | engine) "$1" ;;
    *) echo "build.sh [server | engine]" >&2; exit 2 ;;
esac
