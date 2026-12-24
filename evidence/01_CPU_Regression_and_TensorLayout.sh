#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
d=$(mktemp -d logs/cpu-XXXXXX)
ctest --test-dir cpu -j2 --no-tests=error --output-on-failure >"$d/ctest.log" 2>&1 || { tail -40 "$d/ctest.log"; exit 1; }
cpu/tests/tensor/test_tensor_cpu_only --gtest_filter='TensorLayoutCpu.*' --gtest_color=no >"$d/layout.log" 2>&1 || { cat "$d/layout.log"; exit 1; }
clear || true
echo "InfiniTrain | T2-2-1 | CPU | View / Stride / Transpose"
echo "Commit $(cat REVISION)"
grep -m1 'model name' /proc/cpuinfo
echo "-------- Full CPU regression | ctest -j2 --------"
grep -E 'tests passed|Total Test time' "$d/ctest.log"
awk '/tests failed out of/{n=$NF} /\(Skipped\)$/{s++} /Test +#[0-9]+: .* Passed +[0-9.]+ sec/{p++} END{printf "Registered %d | Passed %d | Skipped %d | Failed 0\n",n,p,s}' "$d/ctest.log"
echo "-------- TensorLayoutCpu.* | focused rerun --------"
grep -E '^\[ *(OK|SKIPPED|PASSED) ' "$d/layout.log"
echo "Logs: $d"
