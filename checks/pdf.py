"""Compares the text that Flint gets from PDF files with pdfminer and pypdf: python checks/pdf.py <folder>

There is no right answer to compare with, so the libraries are also compared with each other.
1 means that both found the same words equally often.
"""
import logging
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

import pypdf
from pdfminer.high_level import extract_text

from common import ROOT


def words(text):
    return Counter(re.findall(r"\w+", text.lower()))


def alike(a, b):
    return 2 * (a & b).total() / max(1, a.total() + b.total())


def flint(path):
    with tempfile.NamedTemporaryFile() as out:
        subprocess.run([ROOT / "target/release/check", "pdf", path, out.name], check=True, capture_output=True)
        return Path(out.name).read_text()


logging.disable(logging.CRITICAL)
rows = []
for path in sorted(Path(sys.argv[1]).rglob("*.pdf")):
    try:
        ours, miner = words(flint(path)), words(extract_text(path))
        other = words("\n".join(page.extract_text() for page in pypdf.PdfReader(path).pages))
    except Exception as error:  # protected files, scans and damaged ones
        print(f"{path.name[:50]:50} left out: {type(error).__name__}")
        continue
    rows.append((alike(ours, miner), alike(ours, other), alike(miner, other)))
    print(f"{path.name[:50]:50} {miner.total():7,} words   " + "   ".join(f"{r:.3f}" for r in rows[-1]))
for name, column in zip(("Flint and pdfminer", "Flint and pypdf", "pdfminer and pypdf"), zip(*rows)):
    print(f"{name}: {median(column):.3f} in the middle, {min(column):.3f} at worst")
