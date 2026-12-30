#!/usr/bin/env python3
"""Amazon Books 高并发在线排序服务（_serving）。

启动：
  uvicorn server_serving:app --host 127.0.0.1 --port 8390 --workers 1 --loop asyncio \
      --no-access-log

接口：
  GET  /health                    健康检查 / 模型列表
  GET  /stats                     动态批处理统计
  POST /v1/rank                   CTR 打分 + top-K 快速排序
  POST /v1/score                  仅打分，不排序
"""
import gc
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from engine_serving import MODEL_NAMES, RankingEngine, topk_fast

ROOT = os.environ.get("SERVING_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPZ = os.path.join(ROOT, "data/processed/dataset.npz")
DEVICE = os.environ.get("SERVING_DEVICE", "cuda:1")
MAX_BATCH = int(os.environ.get("SERVING_MAX_BATCH", "1024"))
BATCH_WAIT_MS = float(os.environ.get("SERVING_BATCH_WAIT_MS", "2.0"))

engine = None


@asynccontextmanager
async def lifespan(app):
    global engine
    gc.disable()  # 长驻推理服务：避免周期性 full GC 造成 P99 尖刺
    t0 = time.perf_counter()
    engine = RankingEngine(ROOT, NPZ, device=DEVICE, max_batch=MAX_BATCH,
                           batch_wait_ms=BATCH_WAIT_MS)
    print(f"[serving] loaded {len(engine.models)} models on {DEVICE} in {time.perf_counter()-t0:.2f}s "
          f"(users={engine.store.n_users}, items={engine.store.n_items})", flush=True)
    yield


app = FastAPI(title="Amazon Books Ranking Serving", lifespan=lifespan)


class RankRequest(BaseModel):
    uid: int = Field(ge=1)
    candidates: list[int] = Field(min_length=1, max_length=2000)
    topk: int = Field(default=10, ge=1, le=200)
    models: list[str] = Field(default_factory=lambda: ["din_v5"])
    rank_by: str | None = None
    compact: bool = False


@app.get("/health")
async def health():
    return {"status": "ok", "device": DEVICE, "models": list(MODEL_NAMES),
            "max_batch": MAX_BATCH, "batch_wait_ms": BATCH_WAIT_MS}


@app.get("/stats")
async def stats():
    with engine.stats_lock:
        s = dict(engine.stats)
    s["avg_batch_items"] = round(s["items"] / max(1, s["batches"]), 2)
    s["avg_infer_ms_per_batch"] = round(1000.0 * s["infer_sec"] / max(1, s["batches"]), 3)
    return s


@app.post("/v1/score")
async def score(req: RankRequest):
    wanted = [m for m in dict.fromkeys(req.models) if m in MODEL_NAMES]
    if not wanted:
        wanted = ["din_v5"]
    t0 = time.perf_counter()
    res = await engine.submit([req.uid] * len(req.candidates), req.candidates, wanted)
    return {"uid": req.uid, "n": len(req.candidates), "server_ms": round(1000 * (time.perf_counter() - t0), 3),
            "scores": {k: v.tolist() for k, v in res.items()}}


@app.post("/v1/rank")
async def rank(req: RankRequest):
    wanted = [m for m in dict.fromkeys(req.models) if m in MODEL_NAMES]
    if not wanted:
        wanted = ["din_v5"]
    rank_by = req.rank_by if req.rank_by in wanted else wanted[0]
    t0 = time.perf_counter()
    res = await engine.submit([req.uid] * len(req.candidates), req.candidates, wanted)
    order = topk_fast(res[rank_by], req.topk)
    cands = np.asarray(req.candidates, dtype=np.int64)
    if req.compact:
        items = [{"iid": int(cands[j]), "score": round(float(res[rank_by][j]), 5)} for j in order]
    else:
        items = [{"iid": int(cands[j]), "score": round(float(res[rank_by][j]), 5),
                  "all_scores": {k: round(float(v[j]), 5) for k, v in res.items()}} for j in order]
    return {"uid": req.uid, "n_candidates": len(req.candidates), "topk": len(order),
            "rank_by": rank_by, "server_ms": round(1000 * (time.perf_counter() - t0), 3),
            "items": items}
