"""Compares the search graph with hnswlib, the library most vector databases started from.

Both get the same vectors and the same settings, and both use one core. The right answers come from
comparing every question with every passage. Run checks/search.py first, it makes the vectors.
"""
import json
import subprocess
import sys
import tempfile
import time

import hnswlib
import numpy as np

from common import DATA, ROOT

NAME, WIDTH, COUNT, LINKS, BUILD = (sys.argv[1:] or ["fiqa"])[0], 384, 10, 16, 200
EFFORTS = [10, 20, 40, 64, 100, 200, 400]

files = [DATA / f"{NAME}.{kind}.f32" for kind in ("embed", "embed-questions")]
passages, questions = (np.fromfile(f, "<f4").reshape(-1, WIDTH) for f in files)
right = np.argsort(-questions @ passages.T, axis=1)[:, :COUNT]


def recall(found):
    return float(np.mean([len(set(a) & set(b)) / COUNT for a, b in zip(found, right.tolist())]))


rows = {"flint": [], "hnswlib": []}
with tempfile.TemporaryDirectory() as folder:
    command = [ROOT / "target/release/check", "graph", *files, WIDTH, COUNT, ",".join(map(str, EFFORTS)), f"{folder}/found"]
    said = subprocess.run(list(map(str, command)), check=True, capture_output=True, text=True, env={"CORES": "1"}).stdout.split("\n")
    built = {"flint": float(said[0])}
    for line in said[1:-1]:
        effort, speed = line.split()
        found = [[p for p, _ in f] for f in json.load(open(f"{folder}/found.{effort}"))]
        rows["flint"].append((int(effort), round(recall(found), 4), float(speed)))

index = hnswlib.Index("ip", WIDTH)
index.init_index(len(passages), M=LINKS, ef_construction=BUILD, random_seed=1)
index.set_num_threads(1)
start = time.perf_counter()
index.add_items(passages)
built["hnswlib"] = round(time.perf_counter() - start, 1)
for effort in EFFORTS:
    index.set_ef(effort)
    start = time.perf_counter()
    found = index.knn_query(questions, COUNT)[0].tolist()
    rows["hnswlib"].append((effort, round(recall(found), 4), round(len(questions) / (time.perf_counter() - start), 1)))

print(f"{NAME}: {len(passages):,} passages, seconds to build: {built}")
for who, list_ in rows.items():
    print(who, *[f"\n  effort {e:3}: finds {r:.1%} of the {COUNT} closest, {s:,.0f} questions per second" for e, r, s in list_])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / f"results/graph-{NAME}.json").write_text(json.dumps({"passages": len(passages), "build seconds": built, "effort, recall, speed": rows}, indent=1) + "\n")
