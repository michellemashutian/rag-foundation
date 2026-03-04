from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from pypdf import PdfReader
from docx import Document as DocxDocument

@dataclass
class LoadedDoc:
    source: str
    text: str
    meta: dict

def load_pdf(path: str) -> LoadedDoc:
    reader = PdfReader(path)
    pages = []
    for i, p in enumerate(reader.pages):
        t = p.extract_text() or ""
        pages.append(f"[page={i+1}]\n{t}")
    text = "\n\n".join(pages)
    return LoadedDoc(source=os.path.basename(path), text=text, meta={"type": "pdf"})

def load_docx(path: str) -> LoadedDoc:
    doc = DocxDocument(path)
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(lines)
    return LoadedDoc(source=os.path.basename(path), text=text, meta={"type": "docx"})

def load_txt(path: str) -> LoadedDoc:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return LoadedDoc(source=os.path.basename(path), text=text, meta={"type": "txt"})

def load_file(path: str) -> LoadedDoc:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in [".txt", ".md"]:
        return load_txt(path)
    raise ValueError(f"Unsupported file extension: {ext}")