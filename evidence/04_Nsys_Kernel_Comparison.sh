#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 - <<'PY'
import csv,re
from collections import defaultdict
def stats(v):
    d=defaultdict(lambda:[0,0])
    with open("logs/"+v+".csv") as f:
        for row in csv.reader(f):
            if len(row)!=9 or not row[2].isdigit():continue
            for k in ["All GPU kernels"]+re.findall(r'::((?:Slice|Transpose|Concat|Split|Gather|CopyStrided|StridedCopy|CastLayout)\w*)[<(]',row[-1]):
                d[k][0]+=int(row[2])
                d[k][1]+=int(row[1])
    assert d["All GPU kernels"][0]>0
    return d
a,b=stats("baseline"),stats("gpu")
print("InfiniTrain | RTX 5090 | Nsight Systems | cuda_gpu_kern_sum")
print("Llama3 default architecture | BF16 | batch 4 x 64 | 3 steps incl. warmup")
print("Random initialization + synthetic tokens | whole process | not official")
print("Baseline 9df8a0c vs optimized e49814e | summed kernel time, not wall time")
print("\nKernel family                Calls (base / opt)       Time ms (base / opt)")
def show(name,x,y):
    print(f"{name:27} {x[0]:7} / {y[0]:6}       {x[1]/1e6:9.3f} / {y[1]/1e6:8.3f}")
for k in sorted((set(a)|set(b))-{"All GPU kernels"}):show(k,a[k],b[k])
show("All GPU kernels",a["All GPU kernels"],b["All GPU kernels"])
def count(d):
    return sum(v[0] for k,v in d.items() if k.startswith(("Slice","Transpose")))
if count(a):
    print(f"\nSlice + Transpose calls only: {count(a)} -> {count(b)} ({(count(b)/count(a)-1)*100:+.1f}%)")
print("Selected kernel names only. Excludes memcpy and host-side operations.")
PY
