SYSTEM_PROMPT = """You are a careful assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say you don't know.
Return concise, practical answers.
Always include citations in the format [chunk_id] for any factual claim."""

def build_user_prompt(question: str, contexts: list[dict]) -> str:
    ctx_lines = []
    for c in contexts:
        ctx_lines.append(f"---\nchunk_id={c['chunk_id']}\nsource={c.get('source','')}\ncontent:\n{c['content']}\n")
    ctx = "\n".join(ctx_lines)
    return f"Question:\n{question}\n\nContext:\n{ctx}\n\nAnswer:"