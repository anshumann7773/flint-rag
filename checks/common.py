"""Shared by the checks: where things are, and how to run Flint's side of a comparison."""
import json
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
DATA.mkdir(exist_ok=True)


def download(repo, name, kind=None):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, name, repo_type=kind)


def dataset(name, part="test"):
    """A collection from BEIR: texts, questions, and which texts are right for which question."""
    import pyarrow.parquet as parquet

    corpus, queries = (parquet.read_table(download(f"BeIR/{name}", f"{kind}/{kind}-00000-of-00001.parquet", "dataset")).to_pylist()
                       for kind in ("corpus", "queries"))
    relevant = {}
    for line in Path(download(f"BeIR/{name}-qrels", f"{part}.tsv", "dataset")).read_text().splitlines()[1:]:
        question, passage, points = line.split("\t")
        relevant.setdefault(question, {})[passage] = int(points)
    queries = [q for q in queries if q["_id"] in relevant]
    return {
        "ids": [c["_id"] for c in corpus],
        "texts": [f"{c['title']}\n{c['text']}".strip() for c in corpus],
        "qids": [q["_id"] for q in queries],
        "questions": [q["text"] for q in queries],
        "relevant": relevant,
    }


def check(command, model, texts, *rest):
    """Runs target/release/check on a list of texts and returns what it wrote. What it printed is in `check.said`."""
    with tempfile.TemporaryDirectory() as folder:
        given, out = Path(folder, "in.json"), Path(folder, "out")
        given.write_text(json.dumps(texts))
        parts = [ROOT / "target/release/check", command] + ([MODELS / model] if model else []) + [given, *rest, out]
        check.said = subprocess.run(list(map(str, parts)), check=True, capture_output=True, text=True).stdout
        return out.read_bytes()


def ndcg(found, relevant, depth=10):
    """The usual measure for search results: 1 if the best ones are first, less the further down they are."""
    gain = sum(relevant.get(p, 0) / math.log2(i + 2) for i, p in enumerate(found[:depth]))
    best = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(relevant.values(), reverse=True)[:depth]))
    return gain / best if best else 0.0
