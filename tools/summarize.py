"""Print medians from one capture and save them as Markdown. Standard library only.
Usage: python summarize.py results/<file>.csv"""
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

path = Path(sys.argv[1])
meta, rows = {}, []
for line in path.read_text(encoding="utf-8").splitlines():
    f = line.split(",")
    if f[0] == "META":
        meta[f[1]] = f[2]
    elif f[0] == "DATA":
        rows.append(f[1:])
bench = meta["exp"]
out = [f"# {path.stem}", "", ", ".join(f"{k}={v}" for k, v in meta.items()), ""]
if bench.startswith("memory_"):
    data = defaultdict(list)
    for r in rows:                      # round, group, core 1 (memory, op, KB), core 0 (memory, op, KB), MB/s, MB/s
        data[tuple(r[2:8])].append((float(r[8]), float(r[9])))
    name = lambda mem, op, kb: "idle" if op == "none" else op if op == "compute" else f"{mem} {op} {kb} KB"
    out += ["| Core 1 | Core 0 | Core 1, MB/s | Core 0, MB/s |", "|---|---|---|---|"]
    for k, v in data.items():
        out.append(f"| {name(*k[:3])} | {name(*k[3:])} | {median(x[0] for x in v):.1f} | {median(x[1] for x in v):.1f} |")
else:
    first = {"tflite_placement": 7, "cache_counters": 6, "camera_inference": 10}[bench]    # first timing column
    cycles, loads, worst = defaultdict(list), [], 0
    for r in rows:                      # round, model, arena, weights, core 0 load, largest output difference, ...
        cycles[tuple(r[1:4]), r[4]] += [int(x.split(":")[0]) for x in r[first:]]
        loads += [r[4]] if r[4] not in loads else []
        worst = max(worst, int(r[5]))
    loads.sort()
    out += ["Median inference time in ms by core 0 workload:", "",
            "| Model | Arena | Weights | " + " | ".join(loads) + " |", "|---" * (3 + len(loads)) + "|"]
    for c in sorted({k[0] for k in cycles}):
        out.append(f"| {' | '.join(c)} | " + " | ".join(
            f"{median(cycles[c, a]) / int(meta['cpu_mhz']) / 1000:.2f}" if cycles[c, a] else "-" for a in loads) + " |")
    out += ["", f"Largest output difference from the TensorFlow Lite reference: {worst}"]
text = "\n".join(out) + "\n"
path.with_suffix(".md").write_text(text, encoding="utf-8")
print(text)
