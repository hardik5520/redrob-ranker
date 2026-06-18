"""I/O helpers: stream candidates from JSONL(.gz), read the JD from docx/md."""
from __future__ import annotations
import gzip
import json
import os
import re
import zipfile
import html
from typing import Iterator, Dict, Any, List


def open_maybe_gzip(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def stream_candidates(path: str) -> Iterator[Dict[str, Any]]:
    """Yield candidate dicts one at a time (memory-safe for the 487MB file)."""
    with open_maybe_gzip(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: str) -> List[Dict[str, Any]]:
    return list(stream_candidates(path))


def read_docx_text(path: str) -> str:
    z = zipfile.ZipFile(path)
    xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("</w:p>", "\n")
    xml = re.sub(r"<w:tab[^>]*/>", "\t", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    return html.unescape(text)


def read_jd(path: str) -> str:
    """Read the job description from .docx, .md, or .txt."""
    if path.endswith(".docx"):
        return read_docx_text(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
