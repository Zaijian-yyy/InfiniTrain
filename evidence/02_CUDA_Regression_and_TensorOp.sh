#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -L
d=$(mktemp -d logs/cuda-XXXXXX)
ctest --test-dir gpu -L '^cuda$' --no-tests=error --output-on-failure -j1 >"$d/ctest.log" 2>&1 || { tail -35 "$d/ctest.log"; exit 1; }
gpu/tests/tensor/test_tensor_cuda --gtest_filter='*TensorOpTest.*' --gtest_color=no >"$d/tensor.log" 2>&1 || { tail -35 "$d/tensor.log"; exit 1; }
clear || true
echo "InfiniTrain | T2-2-1 | CUDA single GPU | NCCL OFF"
cat REVISION
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
grep -E 'tests passed|Total Test time|\(Skipped\)' "$d/ctest.log"
echo "-------- TensorOpTest.* | focused rerun --------"
grep -E '^\[ *(OK|SKIPPED|PASSED) ' "$d/tensor.log"
echo "Logs: $d"
