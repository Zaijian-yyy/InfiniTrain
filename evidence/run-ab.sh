#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export OMP_NUM_THREADS=16
ulimit -c 0
python3 - <<'PY'
import random,struct
r=random.Random(2026)
n=131072
with open("synthetic.bin","wb") as f:
 f.write(struct.pack("<iii1012x",20240801,1,n))
 f.write(struct.pack("<%dI"%n,*(r.randrange(128000) for _ in range(n))))
PY
bs=${BS:-4}
bin="$1"; if [ "$1" = baseline ]; then bin=base9; fi
"$bin"/llama3 --input_bin "$PWD/synthetic.bin" --device cuda --dtype bfloat16 --batch_size "$bs" --total_batch_size "$((bs*64))" --sequence_length 64 --num_iteration "${STEPS:-6}"
