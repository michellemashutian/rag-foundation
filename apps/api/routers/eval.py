from __future__ import annotations
from fastapi import APIRouter

router = APIRouter()

@router.get("/eval/ping")
async def eval_ping():
    return {"ok": True, "todo": "Add RAG eval pipeline here (Recall@K, Faithfulness, RAGAS, etc.)"}