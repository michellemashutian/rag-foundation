from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass
class Chunk:
    index: int
    text: str
    meta: dict

def recursive_chunk(text: str, max_chars: int = 1800, overlap: int = 200) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    # Prefer splitting on double newlines, then single newline, then sentences-ish, then hard cut.
    seps = ["\n\n", "\n", ". ", "。", " "]
    for sep in seps:
        parts = text.split(sep)
        if len(parts) < 2:
            continue
        chunks = []
        cur = ""
        for p in parts:
            p = p.strip()
            if not p:
                continue
            cand = (cur + (sep if cur else "") + p).strip()
            if len(cand) <= max_chars:
                cur = cand
            else:
                if cur:
                    chunks.append(cur)
                cur = p
        if cur:
            chunks.append(cur)

        # If splitting worked reasonably
        if all(len(c) <= max_chars * 1.3 for c in chunks) and len(chunks) > 1:
            # add overlap
            out = []
            for i, c in enumerate(chunks):
                if i == 0:
                    out.append(c)
                else:
                    prev = out[-1]
                    tail = prev[-overlap:] if overlap > 0 else ""
                    out.append((tail + "\n" + c).strip())
            return out

    # fallback hard cut
    out = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end]
        if out and overlap > 0:
            chunk = text[max(0, start - overlap):end]
        out.append(chunk.strip())
        start += max_chars
    return out

def chunk_document(text: str, source: str) -> List[Chunk]:
    pieces = recursive_chunk(text, max_chars=1800, overlap=200)
    chunks: List[Chunk] = []
    for i, p in enumerate(pieces):
        chunks.append(
            Chunk(
                index=i,
                text=p,
                meta={"source": source},
            )
        )
    return chunks