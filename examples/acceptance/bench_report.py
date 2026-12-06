"""Render bench JSON files as one markdown comparison table.

usage: python bench_report.py FILE[:CU_PER_HOUR] ...
For a cloud file, pass the observed (provider-reported) burn rate to get throughput per CU.
"""
import json
import sys

rows = []
for arg in sys.argv[1:]:
    path, _, rate = arg.partition(":")
    d = json.load(open(path))
    m = d["meta"]
    host = m.get("gpu") or m.get("machine")
    for r in d["results"]:
        if r.get("value") is None:
            rows.append([host, r["backend"], r["device"], r["test"], r["dtype"], "-", "-", "-", "-",
                         (r.get("note") or "")[:60]])
            continue
        per_cu = ""
        if rate:
            per_cu = f"{r['value'] * 3600 / float(rate):,.0f} {r['unit'].split('/')[0]}/CU"
        rows.append([host, r["backend"], r["device"], r["test"], r["dtype"], str(r.get("size", "")),
                     f"{r['value']:,} {r['unit']}", str(r.get("peak_mem_mb") or "-"), r.get("rel_err") or "-",
                     per_cu or "local (0 CU)"])
hdr = ["host", "backend", "device", "test", "precision", "size", "throughput", "peak MB", "rel err vs fp64",
       "per CU"]
print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
for r in rows:
    print("| " + " | ".join(r) + " |")
