#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export BS=4 STEPS=10
for v in baseline gpu; do bash run-ab.sh "$v" >"logs/$v.train" 2>&1; done
export STEPS=3
for v in baseline gpu; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true -o "logs/$v" bash run-ab.sh "$v" >"logs/$v.profile" 2>&1
  nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true "logs/$v.nsys-rep" >"logs/$v.csv" 2>"logs/$v.stats"
done
