from __future__ import annotations
from fastapi import FastAPI

from apps.api.routers.ingest import router as ingest_router
from apps.api.routers.chat import router as chat_router
from apps.api.routers.eval import router as eval_router

app = FastAPI(title="rag-foundation")

app.include_router(ingest_router, tags=["ingest"])
app.include_router(chat_router, tags=["chat"])
app.include_router(eval_router, tags=["eval"])

@app.get("/health")
async def health():
    return {"ok": True}