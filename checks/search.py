"""Measures the search on public test collections (BEIR), next to libraries and published numbers.

The questions and the right passages were chosen by the authors of the collections.
`python checks/search.py` uses the test questions, for the numbers in the README.
`python checks/search.py tune` uses other questions, to choose how the lists are put together.
"""
import json
import sys

import numpy as np

from common import DATA, ROOT, check, dataset, ndcg


def vectors(name, command, texts):
    """The vectors are kept in data/, because the largest collection takes an hour."""
    path = DATA / f"{name}.{command}.f32"
    if not path.exists():
        part = path.with_suffix(".part")
        done = part.stat().st_size // (4 * 384) if part.exists() else 0
        for first in range(done, len(texts), 4096):
            some = texts[first:first + 4096]
            with part.open("ab") as file:
                file.write(check(command.split(".")[-1], "bge-small-q8.gguf", some))
            print(f"  {command}: {first + len(some):,} of {len(texts):,}, {float(check.said):.0f} s", flush=True)
        part.rename(path)
    return np.fromfile(path, "<f4").reshape(len(texts), -1)


def merge(lists, weights=(1, 1, 1), constant=60):
    """The same as `merge` in src/rag.rs."""
    points = {}
    for found, weight in zip(lists, weights):
        for place, passage in enumerate(found):
            points[passage] = points.get(passage, 0) + weight / (constant + 1 + place)
    return sorted(points, key=lambda p: (-points[p], p))


def judge(questions, found, texts, depth=20):
    pairs = [t for q, f in zip(questions, found) for p in f[:depth] for t in (q, texts[p])]
    scores = iter(np.frombuffer(check("judge", "minilm-q8.gguf", pairs), "<f4"))
    return [sorted(f[:depth], key=lambda p, s=dict((p, next(scores)) for p in f[:depth]): -s[p]) for f in found]


def lists(name, part, data):
    """What each way of searching finds, as lists of passage numbers."""
    texts, questions = data["texts"], data["questions"]
    goals = vectors(name, "embed-questions" if part == "test" else f"{part}.embed-questions", questions)
    passages = vectors(name, "embed", texts)
    meaning = np.argsort(-goals @ passages.T, axis=1)[:, :100].tolist()
    with_file = DATA / f"questions-{name}-{part}.json"
    with_file.write_text(json.dumps(questions))
    words = [[p for p, _ in f] for f in json.loads(check("words", None, texts, with_file, 100))]
    both = [merge([a[:50], b[:50]]) for a, b in zip(words, meaning)]
    return words, meaning, both, judge(questions, both, texts)


def score(data, found):
    return float(np.mean([ndcg([data["ids"][p] for p in f], data["relevant"][q]) for q, f in zip(data["qids"], found)]))


def tune():
    for name, part in [("scifact", "train"), ("nfcorpus", "dev")]:
        data = dataset(name, part)
        words, meaning, both, judged = lists(name, part, data)
        print(name, len(data["questions"]), "questions", {"both": round(score(data, both), 4), "judge alone": round(score(data, judged), 4)})
        for weight in (0.5, 1, 1.5, 2, 3, 5):
            # The judge has read only 20 passages, and only those can win.
            mixed = [[p for p in merge([w[:50], m[:50], j], (1, 1, weight)) if p in j] for w, m, j in zip(words, meaning, judged)]
            print(f"  judge counts {weight} times: {score(data, mixed):.4f}", flush=True)


def test(names):
    import bm25s
    import Stemmer

    for name in names:
        data = dataset(name)
        texts, questions = data["texts"], data["questions"]
        print(name, f"{len(texts):,} passages, {len(questions)} questions", flush=True)
        words, meaning, both, judged = lists(name, "test", data)
        mixed = [merge([w[:50], m[:50], j], (1, 1, JUDGE)) for w, m, j in zip(words, meaning, judged)]
        stemmer = Stemmer.Stemmer("porter")
        library = bm25s.BM25(method="lucene", k1=0.9, b=0.4)
        library.index(bm25s.tokenize(texts, stemmer=stemmer, show_progress=False), show_progress=False)
        found, _ = library.retrieve(bm25s.tokenize(questions, stemmer=stemmer, show_progress=False), k=100, show_progress=False)
        ways = {"words": words, "words, bm25s": found.tolist(), "meaning": meaning, "both": both, "judge alone": judged, "all three": mixed}
        row = {way: round(score(data, f), 4) for way, f in ways.items()}
        print(" ", row, flush=True)
        path = ROOT / "results/search.json"
        path.parent.mkdir(exist_ok=True)
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(old | {name: {"passages": len(texts), "questions": len(questions), "ndcg@10": row}}, indent=2) + "\n")


JUDGE = 5  # how much the judge counts, chosen with `tune` and with answers.py

if __name__ == "__main__":
    tune() if sys.argv[1:] == ["tune"] else test(sys.argv[1:] or ["scifact", "nfcorpus", "fiqa"])
