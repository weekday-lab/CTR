#!/usr/bin/env python3
"""高并发压测脚本（_serving）：测 QPS / P50 / P75 / P99 端到端响应。

用法：
  python bench_serving.py --url http://127.0.0.1:8390/v1/rank \
      --models din_v5 --concurrency 64 --requests 3000 --candidates 30
"""
import argparse
import asyncio
import json
import os
import random
import time

import aiohttp
import numpy as np

ROOT = os.environ.get("SERVING_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META = os.path.join(ROOT, "data/processed/meta.json")


def percentile(vals, q):
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


async def run_once(session, url, body, out):
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=body) as resp:
            data = await resp.json()
            dt = (time.perf_counter() - t0) * 1000.0
            out.append((dt, resp.status, data.get("server_ms", 0.0)))
    except Exception as e:
        out.append(((time.perf_counter() - t0) * 1000.0, str(e)[:60], 0.0))


async def load(session, url, body_template, uids, n_items, concurrency, total, candidates):
    per = total // concurrency
    extra = total % concurrency
    out = []
    wall0 = time.perf_counter()

    async def worker(wid, count):
        rnd = random.Random(1000 + wid)
        local = []
        for _ in range(count):
            uid = int(rnd.choice(uids))
            cands = rnd.sample(range(1, n_items), candidates)
            body = dict(body_template, uid=uid, candidates=cands)
            t0 = time.perf_counter()
            try:
                async with session.post(url, json=body) as resp:
                    await resp.json(content_type=None)
                    local.append(((time.perf_counter() - t0) * 1000.0, resp.status))
            except Exception as e:
                local.append(((time.perf_counter() - t0) * 1000.0, str(e)[:60]))
        return local

    tasks = [asyncio.create_task(worker(w, per + (1 if w < extra else 0))) for w in range(concurrency)]
    parts = await asyncio.gather(*tasks)
    wall = time.perf_counter() - wall0
    for p in parts:
        out.extend(p)
    return wall, out


def summarize(wall, out):
    lats = np.array([x[0] for x in out], dtype=np.float64)
    ok = sum(1 for x in out if x[1] == 200)
    return {
        "requests": len(out), "ok": ok, "errors": len(out) - ok,
        "wall_sec": round(wall, 3),
        "qps": round(ok / wall, 1),
        "p50_ms": round(percentile(lats, 50), 2),
        "p75_ms": round(percentile(lats, 75), 2),
        "p90_ms": round(percentile(lats, 90), 2),
        "p99_ms": round(percentile(lats, 99), 2),
        "max_ms": round(float(lats.max()), 2),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8390/v1/rank")
    ap.add_argument("--models", default="din_v5", help="逗号分隔，all 表示全部 5 个")
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--requests", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    meta = json.load(open(META))
    n_items = meta["n_items"]
    data = np.load(os.path.join(ROOT, "data/processed/dataset.npz"))
    uids = np.unique(data["test_uid"])
    models = list(["din_v5", "dinv2", "mmoe_v5", "mmoev2", "din_mmoe_v5"]) if args.models == "all" \
        else [m.strip() for m in args.models.split(",") if m.strip()]
    body = {"topk": args.topk, "models": models, "rank_by": models[0], "compact": True}

    timeout = aiohttp.ClientTimeout(total=30)
    connector = aiohttp.TCPConnector(limit=args.concurrency * 2, keepalive_timeout=30)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        w, warm = await load(session, args.url, body, uids, n_items,
                             min(args.concurrency, 16), args.warmup, args.candidates)
        print(f"[warmup] {args.warmup} reqs, errors={sum(1 for x in warm if x[1]!=200)}, {w:.2f}s", flush=True)
        wall, out = await load(session, args.url, body, uids, n_items,
                               args.concurrency, args.requests, args.candidates)
        res = summarize(wall, out)
        res.update({"url": args.url, "models": models, "concurrency": args.concurrency,
                    "candidates": args.candidates, "topk": args.topk})
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    asyncio.run(main())
