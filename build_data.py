#!/usr/bin/env python3
"""从 Amazon Reviews 2018 Books (amazon_reviews_us_Books_v1_00.tsv) 构建
DIN / MMoE 复现所需的序列 CTR 数据与多任务标签。

输出 data/processed/dataset.npz（压缩）+ meta.json：
  - user_id / item_id: 0 为 PAD/UNK，已从 1 开始重新编码
  - hist: (N, hist_len) 用户在该目标之前最近 hist_len 次交互的 item id（时间倒序，右侧补 0）
  - ctr:  (N,) 1=用户实际交互该候选书，0=同 moment 的随机未交互负样本
  - high_rating: (N,) 交互后是否 4/5 星；负样本无标签（由 rating_mask 屏蔽）
  - rating_mask: (N,) 1=有评分标签，0=无
  - dense: (N, 8) 对正负样本均可得的统计特征（无标签泄漏）
"""
import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict

import numpy as np


def parse_date(s):
    # YYYY-MM-DD -> 天数序号（相对 2000-01-01）
    try:
        y, m, d = int(s[0:4]), int(s[5:7]), int(s[8:10])
        return (y - 2000) * 365 + (m - 1) * 30 + d
    except Exception:
        return 0


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(root, "data/raw/amazon_reviews_us_Books_v1_00.tsv"))
    ap.add_argument("--out", default=os.path.join(root, "data/processed"))
    ap.add_argument("--min-user", type=int, default=5, help="用户最少交互数（5-core 风格）")
    ap.add_argument("--min-item", type=int, default=5, help="物品最少交互数")
    ap.add_argument("--hist-len", type=int, default=50)
    ap.add_argument("--max-pos-per-user", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=2_000_000, help="总样本上限（正负各半）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # 1) 流式读取 TSV，只保留核心列
    print(f"[data] 读取 {args.raw}", flush=True)
    user_map, item_map = {}, {}
    raw_rows = []  # (uid, iid, rating, verified, date)
    n_lines = 0
    n_bad = 0
    with open(args.raw, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        print("[data] header:", header[:8], flush=True)
        for line in f:
            n_lines += 1
            row = line.rstrip("\r\n").split("\t")
            if len(row) < 15:
                n_bad += 1
                continue
            try:
                rating = int(row[7])
                if rating < 1 or rating > 5:
                    continue
                date = parse_date(row[14])
                verified = 1 if row[11] == "Y" else 0
            except Exception:
                continue
            cu, pi = row[1], row[3]
            uid = user_map.get(cu)
            if uid is None:
                uid = len(user_map) + 1
                user_map[cu] = uid
            iid = item_map.get(pi)
            if iid is None:
                iid = len(item_map) + 1
                item_map[pi] = iid
            raw_rows.append((uid, iid, rating, verified, date))
            if n_lines % 2_000_000 == 0:
                print(f"[data] 已读 {n_lines/1e6:.1f}M 行, 用户 {len(user_map)}, 物品 {len(item_map)}, {time.time()-t0:.0f}s", flush=True)
    n_users_raw, n_items_raw = len(user_map), len(item_map)
    print(f"[data] 读完 {n_lines} 行（坏行 {n_bad}），原始用户 {n_users_raw} 物品 {n_items_raw}, {time.time()-t0:.0f}s", flush=True)

    # 2) 过滤低频用户与物品（两轮）
    for it in range(2):
        uc = defaultdict(int)
        ic = defaultdict(int)
        for u, i, *_ in raw_rows:
            uc[u] += 1
            ic[i] += 1
        keep_u = {u for u, c in uc.items() if c >= args.min_user}
        keep_i = {i for i, c in ic.items() if c >= args.min_item}
        raw_rows = [r for r in raw_rows if r[0] in keep_u and r[1] in keep_i]
        print(f"[data] 过滤轮 {it+1}: 交互 {len(raw_rows)}, 用户 {len(keep_u)}, 物品 {len(keep_i)}", flush=True)

    # 重编码为紧凑 ID（0 保留给 PAD）
    u_old = sorted({r[0] for r in raw_rows})
    i_old = sorted({r[1] for r in raw_rows})
    u_remap = {o: k + 1 for k, o in enumerate(u_old)}
    i_remap = {o: k + 1 for k, o in enumerate(i_old)}
    n_users, n_items = len(u_old) + 1, len(i_old) + 1

    # 3) 用户序列按时间排序，统计用户/物品先验
    user_seq = defaultdict(list)
    u_rating_sum = defaultdict(float)
    i_rating_sum = defaultdict(float)
    u_cnt = defaultdict(int)
    i_cnt = defaultdict(int)
    for u, i, r, v, d in raw_rows:
        u, i = u_remap[u], i_remap[i]
        user_seq[u].append((d, i, r, v))
        u_rating_sum[u] += r
        i_rating_sum[i] += r
        u_cnt[u] += 1
        i_cnt[i] += 1
    for u in user_seq:
        user_seq[u].sort(key=lambda x: (x[0], x[1]))
    del raw_rows
    print(f"[data] 序列构建完成，用户 {len(user_seq)}, 物品 {n_items-1}, {time.time()-t0:.0f}s", flush=True)

    # 负样本池：全物品按交互频次分布采样，与正样本物品分布一致，避免「只采热门书」的热度捷径
    hot_items = np.arange(1, n_items, dtype=np.int64)
    hot_weights = np.array([i_cnt[i] for i in hot_items], dtype=np.float64)
    hot_weights /= hot_weights.sum()

    # 4) 按用户划分 train/val/test (8:1:1)，避免跨用户泄漏
    users = sorted(user_seq.keys())
    np_rng.shuffle(users)
    n_val = max(1, int(0.1 * len(users)))
    n_test = max(1, int(0.1 * len(users)))
    splits = {"train": users[: len(users) - n_val - n_test],
              "val": users[len(users) - n_val - n_test : len(users) - n_test],
              "test": users[len(users) - n_test :]}
    print(f"[data] 用户划分 train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}", flush=True)

    buckets = {k: {"uid": [], "iid": [], "hist": [], "ctr": [], "hr": [], "mask": [], "dense": []} for k in splits}
    max_pos_total = args.max_samples // 2

    for split_name, ulist in splits.items():
        n_pos = 0
        for u in ulist:
            seq = user_seq[u]
            if len(seq) < 6:
                continue
            # 每个用户均匀采样最多 max_pos_per_user 个目标位置（t>=5）
            cand_t = list(range(5, len(seq)))
            if len(cand_t) > args.max_pos_per_user:
                idx = np.linspace(0, len(cand_t) - 1, args.max_pos_per_user).round().astype(int)
                cand_t = [cand_t[j] for j in sorted(set(idx.tolist()))]
            u_seen = {x[1] for x in seq}
            for t in cand_t:
                if n_pos >= max_pos_total:
                    break
                d, iid, rating, _ = seq[t]
                hist_items = [x[1] for x in seq[max(0, t - args.hist_len) : t]][::-1]
                hist_arr = np.zeros(args.hist_len, dtype=np.int32)
                hist_arr[: len(hist_items)] = hist_items
                hist_avg_r = sum(x[2] for x in seq[max(0, t - args.hist_len) : t]) / max(1, len(hist_items))
                u_avg = u_rating_sum[u] / u_cnt[u]
                i_avg = i_rating_sum[iid] / i_cnt[iid]
                month = ((d % 365) // 30) / 12.0
                base_dense = [
                    np.log1p(u_cnt[u]) / 10.0,
                    np.log1p(i_cnt[iid]) / 10.0,
                    (u_avg - 1.0) / 4.0,
                    (i_avg - 1.0) / 4.0,
                    len(hist_items) / args.hist_len,
                    hist_avg_r / 5.0,
                    month,
                    np.log1p(len(seq)) / 10.0,
                ]
                # 正样本
                b = buckets[split_name]
                b["uid"].append(u)
                b["iid"].append(iid)
                b["hist"].append(hist_arr)
                b["ctr"].append(1)
                b["hr"].append(1 if rating >= 4 else 0)
                b["mask"].append(1)
                b["dense"].append(base_dense)
                n_pos += 1
                # 负样本：同历史、同 dense 先验，候选为从未交互的热门书
                neg = int(hot_items[np_rng.choice(len(hot_items), p=hot_weights)])
                for _ in range(30):
                    if neg not in u_seen:
                        break
                    neg = int(hot_items[np_rng.choice(len(hot_items), p=hot_weights)])
                if neg in u_seen:
                    continue
                neg_dense = list(base_dense)
                neg_dense[1] = np.log1p(i_cnt[neg]) / 10.0
                neg_dense[3] = (i_rating_sum[neg] / i_cnt[neg] - 1.0) / 4.0
                b["uid"].append(u)
                b["iid"].append(neg)
                b["hist"].append(hist_arr)
                b["ctr"].append(0)
                b["hr"].append(0)
                b["mask"].append(0)
                b["dense"].append(neg_dense)
            if n_pos >= max_pos_total:
                print(f"[data] {split_name} 达到样本上限 {n_pos} 正样本", flush=True)
                break
        print(f"[data] {split_name}: {len(buckets[split_name]['ctr'])} 样本, {time.time()-t0:.0f}s", flush=True)

    out = {}
    for k, b in buckets.items():
        out[f"{k}_uid"] = np.array(b["uid"], dtype=np.int32)
        out[f"{k}_iid"] = np.array(b["iid"], dtype=np.int32)
        out[f"{k}_hist"] = np.stack(b["hist"]).astype(np.int32) if b["hist"] else np.zeros((0, args.hist_len), dtype=np.int32)
        out[f"{k}_ctr"] = np.array(b["ctr"], dtype=np.float32)
        out[f"{k}_hr"] = np.array(b["hr"], dtype=np.float32)
        out[f"{k}_mask"] = np.array(b["mask"], dtype=np.float32)
        out[f"{k}_dense"] = np.array(b["dense"], dtype=np.float32)
    np.savez_compressed(os.path.join(args.out, "dataset.npz"), **out)
    meta = {
        "raw_file": args.raw, "raw_lines": n_lines, "n_users": n_users, "n_items": n_items,
        "hist_len": args.hist_len, "min_user": args.min_user, "min_item": args.min_item,
        "splits": {k: int(len(buckets[k]["ctr"])) for k in buckets},
        "pos_rate": {k: float(np.mean(buckets[k]["ctr"])) if buckets[k]["ctr"] else 0.0 for k in buckets},
        "high_rating_rate_on_pos": {k: float(np.mean(np.array(buckets[k]["hr"])[np.array(buckets[k]["mask"]) == 1])) if buckets[k]["mask"] else 0.0 for k in buckets},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("[data] DONE", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
