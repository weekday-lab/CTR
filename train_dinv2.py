#!/usr/bin/env python3
"""DinV2：用 GitHub 高星第三方实现 shenweichen/DeepCTR-Torch 的 DIN 类，
在同一份 Amazon Books 数据、同一套双卡 DDP 训练/评测流程下复现。

与 v5 自研 din 的对照要点（对齐项）：
  - 数据：同一个 dataset.npz，同一用户划分 train/val/test，同一 seed/DistributedSampler
  - 超参：epochs=8, batch_size=512, lr=8e-4, AdamW(weight_decay=5e-5),
          warmup 5% + cosine, grad clip 2.0, bf16 autocast, emb_dim=32
  - 评测：全局 gather_object 精确收集，AUC/LogLoss 与 train.py 完全同一函数

实现差异（来自第三方库本身）：
  - AttentionSequencePoolingLayer + LocalActivationUnit（Dice 激活、默认不做 softmax 归一化）
  - DNN 激活按配置（默认 relu），无 t*interest 交互特征
  - 初始化 std=0.0001，l2_reg_embedding=0（避免与 AdamW 重复正则）

用法：
  torchrun --nproc_per_node=2 train_dinv2.py --out-dir ../runs_dinv2/aligned \
      --att-hidden 64,32 --dnn-hidden 128,64
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as base  # 复用 DDP / DataLoader / AUC / LogLoss / save_ckpt

ROOT = os.path.dirname(HERE)
THIRD_PARTY = os.environ.get("DEEPCTR_ROOT", os.path.join(ROOT, "third_party", "DeepCTR-Torch"))
sys.path.insert(0, THIRD_PARTY)
from deepctr_torch.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from deepctr_torch.models.din import DIN


def parse_ints(s):
    return tuple(int(x) for x in s.split(",") if x.strip())


class DinV2Wrapper(nn.Module):
    """把 DeepCTR 的 dict/2D 输入接口包成与 train.py 一致的 batch->[p] 形式。"""
    def __init__(self, raw, device):
        super().__init__()
        self.raw = raw
        self.device = device
        self.field_map = {
            "uid": ("uid", 1),
            "iid": ("iid", 1),
            "dense": ("dense", None),
            "hist_iid": ("hist", None),
            "hist_len": ("hist_len", None),
        }

    def pack_x(self, batch):
        cols = []
        for name, (start, end) in self.raw.feature_index.items():
            if name == "hist_len":
                col = (batch["hist"] != 0).sum(dim=1, keepdim=True).float()
            else:
                key, exp = self.field_map[name]
                col = batch[key]
                if exp == 1:
                    col = col.unsqueeze(1).float()
                elif name == "dense":
                    col = col.float()
                elif name == "hist_iid":
                    col = col.float()
            assert col.shape[1] == end - start, (name, col.shape, start, end)
            cols.append(col)
        return torch.cat(cols, dim=1).to(self.device)

    def forward(self, batch):
        x = self.pack_x(batch)
        p = self.raw(x).squeeze(-1).float()  # DeepCTR 输出 sigmoid 后的概率
        return [p]


@torch.no_grad()
def evaluate_p(model, loader, world, rank, device):
    """与 train.evaluate 完全一致的全局精确收集，区别仅是不再对概率做 sigmoid。"""
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(batch)[0]
        ps.append(p.float().cpu().numpy())
        ys.append(batch["ctr"].cpu().numpy())
    payload = {"y": np.concatenate(ys), "p": np.concatenate(ps)}
    if world > 1:
        gathered = [None] * world
        dist.gather_object(payload, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            return {}
        payload = {k: np.concatenate([g[k] for g in gathered]) for k in gathered[0]}
    y, p = payload["y"], payload["p"]
    return {"auc": base.auc_score(y, p), "logloss": base.logloss(y, p), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/dataset.npz"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--emb-dim", type=int, default=32)
    ap.add_argument("--att-hidden", default="64,32", help="LocalActivationUnit 隐藏层")
    ap.add_argument("--dnn-hidden", default="128,64", help="DNN 隐藏层")
    ap.add_argument("--att-activation", default="Dice")
    ap.add_argument("--dnn-activation", default="relu")
    ap.add_argument("--att-weight-norm", action="store_true", help="attention 是否 softmax 归一化（官方默认 False）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, local_rank, world = base.setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"[dinv2] world={world} lr={args.lr} bs={args.batch_size} epochs={args.epochs} "
              f"emb={args.emb_dim} att={args.att_hidden}/{args.att_activation} "
              f"dnn={args.dnn_hidden}/{args.dnn_activation} norm={args.att_weight_norm}", flush=True)

    data = np.load(args.data)
    meta = json.load(open(os.path.join(os.path.dirname(args.data), "meta.json")))
    n_users, n_items, hist_len = meta["n_users"], meta["n_items"], meta["hist_len"]
    dense_dim = data["train_dense"].shape[1]

    train_loader = base.make_loader(data, "train", args.batch_size, world, rank, True)
    val_loader = base.make_loader(data, "val", args.batch_size, world, rank, False)
    test_loader = base.make_loader(data, "test", args.batch_size, world, rank, False)

    feature_columns = [
        SparseFeat("uid", n_users, embedding_dim=args.emb_dim),
        SparseFeat("iid", n_items, embedding_dim=args.emb_dim),
        DenseFeat("dense", dense_dim),
        VarLenSparseFeat(
            SparseFeat("hist_iid", n_items, embedding_dim=args.emb_dim, embedding_name="iid"),
            maxlen=hist_len, length_name="hist_len"),
    ]
    raw = DIN(feature_columns, ["iid"],
              dnn_hidden_units=parse_ints(args.dnn_hidden),
              dnn_activation=args.dnn_activation,
              att_hidden_size=parse_ints(args.att_hidden),
              att_activation=args.att_activation,
              att_weight_normalization=args.att_weight_norm,
              l2_reg_dnn=0.0, l2_reg_embedding=0.0, dnn_dropout=0.0,
              init_std=0.0001, seed=args.seed, device=device)
    # 0 号 PAD 行清零（与 v5 一致，避免 PAD embedding 引入噪声）
    with torch.no_grad():
        raw.embedding_dict["iid"].weight[0].zero_()
        raw.embedding_dict["uid"].weight[0].zero_()
    model = DinV2Wrapper(raw, device).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    if rank == 0:
        print("[dinv2] feature_index =", dict(raw.feature_index), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-5)
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))))

    history = []
    best_auc, best_epoch, step = -1.0, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        if world > 1:
            train_loader.sampler.set_epoch(epoch)
        model.train()
        win = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(batch)[0]
            # DeepCTR 输出已 sigmoid，BCE on probability 在 autocast 下不安全，移至外部 fp32 计算
            loss = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7).float(), batch["ctr"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            step += 1
            win.append(float(loss.item()))
            if rank == 0 and step % 200 == 0:
                print(f"[train] ep={epoch} step={step}/{total_steps} loss={np.mean(win):.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
                win = []
        if rank == 0:
            base.save_ckpt(os.path.join(args.out_dir, "last"), model, optimizer, scheduler, epoch, step, args, full=True)
        val_res = evaluate_p(model, val_loader, world, rank, device)
        if rank == 0:
            rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(win)) if win else None,
                   "val": val_res, "elapsed": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[eval] ep={epoch} val={json.dumps(val_res, ensure_ascii=False)}", flush=True)
            with open(os.path.join(args.out_dir, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if val_res.get("auc", -1) > best_auc:
                best_auc, best_epoch = val_res["auc"], epoch
                base.save_ckpt(os.path.join(args.out_dir, "best"), model, optimizer, scheduler, epoch, step, args)

    be = torch.tensor([best_epoch], dtype=torch.int32, device=device)
    if world > 1:
        dist.broadcast(be, src=0)
    best_epoch = int(be.item())

    test_res = evaluate_p(model, test_loader, world, rank, device)
    test_best = test_res
    if 0 < best_epoch < args.epochs:
        raw_m = model.module if hasattr(model, "module") else model
        raw_m.load_state_dict(torch.load(os.path.join(args.out_dir, "best", "model.pt"), map_location=device))
        test_best = evaluate_p(model, test_loader, world, rank, device)
    if rank == 0:
        summary = {"model": "dinv2_deepctr_torch", "args": vars(args),
                   "test_last": test_res, "test_best": test_best,
                   "best_epoch": best_epoch, "history": history,
                   "elapsed_sec": round(time.time() - t0, 1)}
        with open(os.path.join(args.out_dir, "results.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[done] test={json.dumps(test_res, ensure_ascii=False)} "
              f"best_ep={best_epoch} test_best={json.dumps(test_best, ensure_ascii=False)} "
              f"total={time.time()-t0:.0f}s", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
