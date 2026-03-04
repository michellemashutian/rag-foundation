from __future__ import annotations

import os
import tempfile
from fastapi import APIRouter, UploadFile, File

from rag.ingestion.loaders import load_file
from rag.ingestion.chunking import chunk_document
from rag.generation.cite import to_context_dicts

router = APIRouter()

@router.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    from apps.api.deps import get_store, get_embedder

    store = get_store()
    embedder = get_embedder()

    suffix = os.path.splitext(file.filename or "")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        path = tmp.name
        tmp.write(await file.read())

    loaded = load_file(path)
    doc_id = store.upsert_document(source=loaded.source, meta=loaded.meta)

    chunks = chunk_document(loaded.text, source=loaded.source)
    texts = [c.text for c in chunks]
    embs = embedder.embed_texts(texts).vectors

    payload = []
    for c, e in zip(chunks, embs):
        meta = dict(c.meta)
        meta.update({"type": loaded.meta.get("type"), "source": loaded.source})
        payload.append((c.index, c.text, meta, e))

    inserted = store.upsert_chunks(doc_id=doc_id, chunks=payload)
    return {"doc_id": doc_id, "source": loaded.source, "chunks": inserted}