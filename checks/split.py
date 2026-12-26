"""Compares the word splitting and the stemmer with Hugging Face's tokenizers and PyStemmer."""
import json
import re

import Stemmer
from tokenizers import Tokenizer

from common import DATA, check, dataset, download

texts = [t for name in ("scifact", "nfcorpus", "fiqa") for t in dataset(name)["texts"]]
texts += ["Ünïcödé ﬁ ½ №5 e\u0301", "हिन्दी में पूछो", "東京 タワー", "😀👍🏽 ok", "a\u00a0b\u200bc", "tabs\t\tand   spaces \n\n x", "I'LL don't 'S"]
(DATA / "texts.json").write_text(json.dumps(texts))
for name, repo, model in [("BERT", "BAAI/bge-small-en-v1.5", "bge-small-q8.gguf"), ("Qwen3", "Qwen/Qwen3-0.6B", "qwen3-0.6b-q8.gguf")]:
    theirs = Tokenizer.from_file(download(repo, "tokenizer.json"))
    theirs.no_truncation()
    theirs.no_padding()
    ours = json.loads(check("split", model, texts))
    right = [e.ids for e in theirs.encode_batch(texts, add_special_tokens=False)]
    same = sum(a == b for a, b in zip(ours, right))
    print(f"{name}: {same} of {len(texts)} texts split exactly alike, {sum(map(len, right)):,} pieces")
    for text, a, b in [x for x in zip(texts, ours, right) if x[1] != x[2]][:8]:
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print("   different:", [theirs.id_to_token(i) for i in b[max(0, at - 2):at + 3]], [theirs.id_to_token(i) for i in a[max(0, at - 2):at + 3]])

words = sorted({w for t in texts for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2})
right = Stemmer.Stemmer("porter").stemWords(words)
ours = json.loads(check("stem", None, words))
print(f"Stemmer: {sum(a == b for a, b in zip(ours, right)):,} of {len(words):,} words alike")
print([(w, a, b) for w, a, b in zip(words, ours, right) if a != b][:10])
