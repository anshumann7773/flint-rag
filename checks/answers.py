"""Measures whole answers on SQuAD 2.0: questions that people wrote about Wikipedia articles.

`python checks/answers.py tune` uses 35 articles from the training part, to choose settings.
`python checks/answers.py test` uses the 35 articles of the official test part, for the numbers in the README.
Half as many questions as the answerable ones are trick questions that the article can't answer.
"""
import json
import random
import re
import string
import sys
from collections import Counter, OrderedDict

import pyarrow.parquet as parquet

from common import DATA, MODELS, ROOT, check, download

ANSWERABLE, TRICKS = 200, 100
NOT_FOUND = "can't find this"


def collection(part):
    name = "train" if part == "tune" else "validation"
    rows = parquet.read_table(download("rajpurkar/squad_v2", f"squad_v2/{name}-00000-of-00001.parquet", "dataset")).to_pylist()
    titles = list(OrderedDict.fromkeys(r["title"] for r in rows))
    if part == "tune":
        titles = random.Random(1).sample(titles, 35)
    rows = [r for r in rows if r["title"] in set(titles)]
    articles = OrderedDict((t, OrderedDict()) for t in titles)
    for r in rows:
        articles[r["title"]][r["context"].strip()] = True
    documents = [text for title, parts in articles.items() for text in (title.replace("_", " "), "\n\n".join(parts))]
    pick = random.Random(2)
    answerable, tricks = (ANSWERABLE, TRICKS) if part == "test" else (ANSWERABLE // 2, TRICKS // 2)
    questions = pick.sample([r for r in rows if r["answers"]["text"]], answerable)
    questions += pick.sample([r for r in rows if not r["answers"]["text"]], tricks)
    return documents, questions


def plain(text):
    """The usual clean-up for SQuAD: small letters, no punctuation, no articles."""
    text = "".join(c for c in text.lower() if c not in string.punctuation + "–—“”‘’")
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def contains(answer, right):
    """Whether one of the accepted answers is in the text, word by word."""
    words = plain(answer)
    return any(r and any(words[i:i + len(r)] == r for i in range(len(words) - len(r) + 1)) for r in map(plain, right))


def main():
    part, model, count = sys.argv[1], (sys.argv[2:] or ["qwen3-0.6b-q8.gguf"])[0], (sys.argv[3:] or ["4"])[0]
    documents, questions = collection(part)
    library = DATA / f"squad-{part}.flint"
    if not library.exists():
        library.write_bytes(check("library", "bge-small-q8.gguf", documents))
    texts = [q["question"] for q in questions]
    path = DATA / f"answers-{part}-{model}-{count}.json"
    if not path.exists() or "again" in sys.argv:
        with_file = DATA / "questions.json"
        with_file.write_text(json.dumps(texts))
        import subprocess
        parts = ["target/release/check", "ask", library, MODELS / "bge-small-q8.gguf", MODELS / "minilm-q8.gguf",
                 "none" if model == "none" else MODELS / model, with_file, count, path]
        subprocess.run(list(map(str, parts)), check=True, cwd=ROOT)
    results = json.loads(path.read_text())

    encoded = [t.encode() for t in documents[1::2]]
    names = [t.replace(" ", "_") for t in documents[::2]]
    tally = Counter()
    for q, r in zip(questions, results):
        q["found"] = [encoded[d][a:b].decode() for d, a, b, _ in r["passages"]]
        refused = NOT_FOUND in r["answer"].lower().replace("’", "'")
        if not q["answers"]["text"]:
            tally["trick refused" if refused else "trick answered"] += 1
            continue
        document = names.index(q["title"])
        start = encoded[document].find(q["context"].strip().encode())
        first = start + len(q["context"][: q["answers"]["answer_start"][0]].encode()) - (len(q["context"]) - len(q["context"].lstrip()))
        place = [i for i, (d, a, b, _) in enumerate(r["passages"]) if d == document and a <= first < b]
        q["right"] = contains(r["answer"], q["answers"]["text"])
        tally["passage found"] += bool(place)
        tally["passage first"] += place == [0]
        tally["right"] += q["right"]
        tally["refused"] += refused and not q["right"]
        tally["wrong"] += not refused and not q["right"]
        tally["right passage, wrong"] += bool(place) and not refused and not q["right"]
        tally["right passage, refused"] += bool(place) and refused and not q["right"]
        # Does the light fall on the right words? Checked for the pieces of the answer that are in the accepted answer.
        if q["right"] and place:
            i, last = place[0], first + len(q["answers"]["text"][0].encode())
            begin = r["passages"][i][1]
            for piece, look in r["looks"]:
                if look and plain(piece) and plain(piece)[0] in plain(q["answers"]["text"][0]):
                    tally["pieces"] += 1
                    tally["light on the answer"] += look[0] == i and look[1] + begin < last and first < look[2] + begin
                    tally["light on the passage"] += look[0] == i
    print(json.dumps(tally, indent=1))
    if "show" in sys.argv:
        for q, r in list(zip(questions, results))[:: 6]:
            print(f"\nQ {q['question']}\n  {q['answers']['text'][:1]} -> {r['answer']}")
    return tally


if __name__ == "__main__":
    main()
