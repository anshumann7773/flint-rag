"""Puts what the website shows about the code and the measurements into web/results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def lines(*names):
    """Lines of code without the tests at the end of a file, comments and empty lines."""
    total = 0
    for name in names:
        code = (ROOT / "src" / name).read_text().split("#[cfg(test)]\nmod tests")[0]
        total += sum(bool(l.strip()) and not l.strip().startswith("//") for l in code.splitlines())
    return total


PARTS = {
    "split": ["wordpiece.rs", "bpe.rs"],
    "search models": ["bert.rs"],
    "writer": ["qwen.rs"],
    "arithmetic": ["simd.rs", "tensor.rs", "math.rs", "pool.rs"],
    "files": ["gguf.rs", "convert.rs", "json.rs"],
    "graph": ["hnsw.rs"],
    "words": ["bm25.rs", "stem.rs"],
    "pdf": ["pdf/mod.rs", "pdf/object.rs", "pdf/font.rs", "pdf/inflate.rs"],
    "pipeline": ["rag.rs", "chunk.rs", "layout.rs"],
}
results = {
    "lines": {name: lines(*files) for name, files in PARTS.items()},
    "engine": lines(*(p.relative_to(ROOT / "src") for p in (ROOT / "src").rglob("*.rs") if p.name not in ("check.rs", "main.rs"))),
    "kilobytes": round((ROOT / "web/flint-relaxed.wasm").stat().st_size / 1000),
}
for path in sorted((ROOT / "results").glob("*.json")):
    results[path.stem] = json.loads(path.read_text())
(ROOT / "web/results.json").write_text(json.dumps(results))
print({k: results[k] for k in ("lines", "engine", "kilobytes")})
