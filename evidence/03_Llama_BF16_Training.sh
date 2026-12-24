#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 - <<'PY'
import re,statistics
print("InfiniTrain | RTX 5090 | Llama3 default architecture | BF16")
print("Random initialization, synthetic tokens (seed 2026) | NOT official evaluation")
print("Batch 4 x sequence 64 | 256 tokens/step | OMP 16 | no profiler")
print("Baseline 9df8a0c vs optimized e49814e | one run each")
runs=[]
for v in ['baseline','gpu']:
    rows=re.findall(r'step\s+(\d+)/10 .*?train loss ([\d.]+).*?\(([\d.]+) ms .*?peak used:\s*(\d+) MB',open('logs/'+v+'.train').read())
    assert [int(x[0]) for x in rows]==list(range(1,11))
    runs.append([list(map(float,x)) for x in rows])
print("\nStep     Base loss    Opt loss     |delta|     Base ms     Opt ms")
for a,b in zip(*runs):
    print(f"{a[0]:4.0f}   {a[1]:11.6f} {b[1]:11.6f} {abs(a[1]-b[1]):11.6f} {a[2]:11.2f} {b[2]:10.2f}")
print("\nSteps 2-10      mean ms     tokens/s    peak used (MB)")
for name,rows in zip(['Baseline','Optimized'],runs):
    ms=statistics.mean(x[2] for x in rows[1:])
    print(f"{name:12} {ms:10.2f} {256000/ms:12.1f} {max(x[3] for x in rows[1:]):17.0f}")
PY
