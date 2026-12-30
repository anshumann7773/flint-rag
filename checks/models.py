"""Compares what the three neural networks give with the originals in PyTorch, which use 32 bits per number."""
import json

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoTokenizer, Qwen3ForCausalLM

from common import MODELS, check, dataset

data = dataset("scifact")
texts = data["texts"][:256]
theirs = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu").encode(texts, normalize_embeddings=True)
ours = np.frombuffer(check("embed", "bge-small-q8.gguf", texts), "<f4").reshape(len(texts), -1)
cosine = (ours * theirs).sum(1)
print(f"Embedding model: cosine with PyTorch {cosine.mean():.5f} on average, {cosine.min():.5f} at worst")

pairs = [[data["questions"][i % 20], texts[i % 20 if i < 20 else i]] for i in range(200)]
theirs = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu").predict(pairs, activation_fn=torch.nn.Identity())
ours = np.frombuffer(check("judge", "minilm-q8.gguf", [t for p in pairs for t in p]), "<f4")
print(f"Re-ranking model: scores differ by {np.abs(ours - theirs).mean():.3f} on average, {np.abs(ours - theirs).max():.3f} at most, range {theirs.min():.1f} to {theirs.max():.1f}")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
lists = [tokenizer(t)["input_ids"][:200] for t in texts[:24]]
model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
with torch.no_grad():
    theirs = np.stack([model(torch.tensor([l])).logits[0, -1].numpy() for l in lists])
for file in ("qwen3-0.6b-q8.gguf", "qwen3-0.6b-q4.gguf"):
    if not (MODELS / file).exists():  # get_models.sh only gets the first one
        continue
    ours = np.frombuffer(check("next", file, lists), "<f4").reshape(len(lists), -1)[:, : theirs.shape[1]]
    same = (ours.argmax(1) == theirs.argmax(1)).sum()
    r = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(ours, theirs)])
    print(f"{file}: same next word in {same} of {len(lists)}, correlation of all scores {r:.5f}")
