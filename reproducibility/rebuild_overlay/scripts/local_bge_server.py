import asyncio
import os
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Union

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


DEFAULT_LOCAL_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "modelscope_cache"
    / "models"
    / "Xorbits--bge-large-en-v1.5"
    / "snapshots"
    / "master"
)
MODEL_NAME = os.getenv(
    "LOCAL_EMBEDDING_MODEL",
    str(DEFAULT_LOCAL_MODEL_PATH if DEFAULT_LOCAL_MODEL_PATH.exists() else "BAAI/bge-large-en-v1.5"),
)
MODEL_DEVICE = os.getenv("LOCAL_EMBEDDING_DEVICE", "cpu")

_model: SentenceTransformer | None = None
_encode_lock: asyncio.Lock | None = None
_cache: OrderedDict[str, list[float]] = OrderedDict()
_cache_max_entries = max(0, int(os.getenv("LOCAL_BGE_CACHE_MAX_ENTRIES", "20000")))
_cache_hits = 0
_cache_misses = 0


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _model, _encode_lock
    _model = SentenceTransformer(MODEL_NAME, device=MODEL_DEVICE)
    _encode_lock = asyncio.Lock()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": MODEL_DEVICE,
        "loaded": _model is not None,
        "cache_entries": len(_cache),
        "cache_max_entries": _cache_max_entries,
        "cache_hits": _cache_hits,
        "cache_misses": _cache_misses,
    }


@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingRequest) -> dict:
    global _model, _encode_lock, _cache_hits, _cache_misses
    if _model is None or _encode_lock is None:
        raise RuntimeError("Model is not loaded")

    texts = request.input if isinstance(request.input, list) else [request.input]
    # SentenceTransformer's CPU model and the shared LRU are not safe under two
    # simultaneous ASGI requests. Serialize only the local embedding section;
    # upstream provider calls remain concurrent across experiment workers.
    async with _encode_lock:
        missing = list(dict.fromkeys(text for text in texts if text not in _cache))
        if missing:
            encoded = _model.encode(
                missing,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            _cache_misses += len(missing)
            for text, vector in zip(missing, encoded):
                _cache[text] = vector.tolist()
                _cache.move_to_end(text)
                while _cache_max_entries and len(_cache) > _cache_max_entries:
                    _cache.popitem(last=False)
        vectors: list[list[float]] = []
        for text in texts:
            vector = _cache.get(text)
            if vector is None:
                # Cache disabled: preserve the original endpoint semantics.
                vector = _model.encode(
                    [text],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0].tolist()
            else:
                _cache_hits += 1
                _cache.move_to_end(text)
            vectors.append(vector)

    data = [
        {
            "object": "embedding",
            "index": index,
            "embedding": vector,
        }
        for index, vector in enumerate(vectors)
    ]

    total_tokens = sum(max(len(text.split()), 1) for text in texts)
    return {
        "object": "list",
        "data": data,
        "model": request.model or MODEL_NAME,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
        "id": f"embd-{uuid.uuid4()}",
        "created": int(time.time()),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "scripts.local_bge_server:app",
        host="127.0.0.1",
        port=int(os.getenv("LOCAL_BGE_PORT", "9011")),
        reload=False,
    )
