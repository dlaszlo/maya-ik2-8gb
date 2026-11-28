#!/usr/bin/env bash
# Builds maya-ik2 for the machine it runs on.  Everything machine-specific comes from the caller's environment:
#   IK2_CUDA_ARCH   the CUDA architectures (CMAKE_CUDA_ARCHITECTURES); default "native" - the GPUs of this machine
#                   (CMake 3.24 or later): such a build runs only on the build machine's kind of card. E.g. "86" for
#                   an RTX 30 card, "89" for an RTX 40, "86;89" for both.
#   IK2_CUDA_ROOT   a CUDA toolkit to use (its bin/nvcc); default: the one CMake finds (nvcc on PATH, /usr/local/cuda)
#   IK2_CXX         a host C++ compiler for both the C++ and the CUDA host code (e.g. g++-13); default: CMake's choice
#   IK2_BUILD_DIR   the build directory; default build-opt in the repository
#   IK2_JOBS        parallel jobs; default: the CPUs online
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
build_dir="${IK2_BUILD_DIR:-$repo_dir/build-opt}"
args=(-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=OFF
      "-DCMAKE_CUDA_ARCHITECTURES=${IK2_CUDA_ARCH:-native}")
if [ -n "${IK2_CUDA_ROOT:-}" ]; then
  args+=("-DCMAKE_CUDA_COMPILER=$IK2_CUDA_ROOT/bin/nvcc" "-DCUDAToolkit_ROOT=$IK2_CUDA_ROOT")
fi
if [ -n "${IK2_CXX:-}" ]; then
  args+=("-DCMAKE_CXX_COMPILER=$IK2_CXX" "-DCMAKE_CUDA_HOST_COMPILER=$IK2_CXX")
fi
cmake -S "$repo_dir" -B "$build_dir" "${args[@]}"
cmake --build "$build_dir" --target maya-ik2 -j "${IK2_JOBS:-$(nproc)}"
