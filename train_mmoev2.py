#!/usr/bin/env python3
"""MmoEV2：用 GitHub 高星第三方实现 shenweichen/DeepCTR-Torch 的 MMOE 类，
在同一份 Amazon Books 数据、同一套双卡 DDP 训练/评测流程下复现。

与自研 mmoe 的对齐项：
  - 数据：同一个 dataset.npz，同一用户划分 train/val/test，同一 seed/DistributedSampler
  - 超参：epochs=8, batch_size=512, lr=8e-4, AdamW(weight_decay=5e-5),
          warmup 5% + cosine, grad clip 2.0, bf16 autocast, emb_dim=32, aux_weight=0.5
  - 评测：全局 gather_object 精确收集，AUC/LogLoss 与 train.py 完全同一函数

实现差异（来自第三方库本身）：
  - expert/gate/tower 用 DNN(glorot_normal 初始化 + ReLU/PReLU/Dice + 层间 dropout)
  - gate 可为多层 DNN（官方默认 gate_dnn_hidden_units=(64,)），最后 Linear(...,num_experts,bias=False)
  - tower 末层带可学习 bias，PredictionLayer 输出 sigmoid 后的概率
  - 输入 embedding 无 padding_idx，需手动清零 0 号 PAD 行

用法：
  torchrun --nproc_per_node=2 train_mmoev2.py --out-dir ../runs_mmoev2/aligned \
      --expert-hidden 128,64 --gate-hidden "" --tower-hidden 64,32 --activation prelu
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
from deepctr_torch.inputs import SparseFeat, DenseFeat
from deepctr_torch.models.multitask.mmoe import MMOE


def parse_ints(s):
    return tuple(int(x) for x in s.split(",") if x.strip())


class MmoEV2Wrapper(nn.Module):
    """把 DeepCTR 的 2D 张量输入接口包成与 train.py 一致的 batch->[p_ctr, p_hr] 形式。"""
    def __init__(self, raw, device):
        super().__init__()
        self.raw = raw
        self.device = device

    def pack_x(self, batch):
        cols = []
        for name, (start, end) in self.raw.feature_index.items():
            if name == "uid":
                col = batch["uid"].unsqueeze(1).float()
            elif name == "iid":
                col = batch["iid"].unsqueeze(1).float()
            elif name == "dense":
                col = batch["dense"].float()
            else:
                raise KeyError(name)
            assert col.shape[1] == end - start, (name, col.shape, start, end)
            cols.append(col)
        return torch.cat(cols, dim=1).to(self.device)

    def forward(self, batch):
        out = self.raw(self.pack_x(batch)).float()  # (B,2) sigmoid 概率
        return [out[:, 0], out[:, 1]]


@torch.no_grad()
def evaluate_p(model, loader, world, rank, device):
    """与 train.evaluate 完全一致的全局精确收集，区别仅是不再对概率做 sigmoid。"""
    model.eval()
    ys, ps, hrs, hps, hms = [], [], [], [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_ctr, p_hr = model(batch)
        ps.append(p_ctr.float().cpu().numpy())
        ys.append(batch["ctr"].cpu().numpy())
        hrs.append(batch["hr"].cpu().numpy())
        hps.append(p_hr.float().cpu().numpy())
        hms.append(batch["mask"].cpu().numpy())
    payload = {"y": np.concatenate(ys), "p": np.concatenate(ps),
               "hr": np.concatenate(hrs), "hp": np.concatenate(hps), "hm": np.concatenate(hms)}
    if world > 1:
        gathered = [None] * world
        dist.gather_object(payload, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            return {}
        payload = {k: np.concatenate([g[k] for g in gathered]) for k in gathered[0]}
    y, p = payload["y"], payload["p"]
    res = {"auc": base.auc_score(y, p), "logloss": base.logloss(y, p), "n": int(len(y))}
    sel = payload["hm"] > 0.5
    if sel.sum() > 0:
        res["aux_auc"] = base.auc_score(payload["hr"][sel], payload["hp"][sel])
        res["aux_logloss"] = base.logloss(payload["hr"][sel], payload["hp"][sel])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/dataset.npz"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--emb-dim", type=int, default=32)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--expert-hidden", default="128,64")
    ap.add_argument("--gate-hidden", default="", help="空表示单层 Linear(in_dim, n_experts)")
    ap.add_argument("--tower-hidden", default="64,32")
    ap.add_argument("--activation", default="prelu")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--init-std", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, local_rank, world = base.setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"[mmoev2] world={world} lr={args.lr} bs={args.batch_size} epochs={args.epochs} "
              f"emb={args.emb_dim} experts={args.n_experts} expert={args.expert_hidden} "
              f"gate={args.gate_hidden} tower={args.tower_hidden} act={args.activation} "
              f"drop={args.dropout} init_std={args.init_std} aux_w={args.aux_weight}", flush=True)

    data = np.load(args.data)
    meta = json.load(open(os.path.join(os.path.dirname(args.data), "meta.json")))
    n_users, n_items = meta["n_users"], meta["n_items"]
    dense_dim = data["train_dense"].shape[1]

    train_loader = base.make_loader(data, "train", args.batch_size, world, rank, True)
    val_loader = base.make_loader(data, "val", args.batch_size, world, rank, False)
    test_loader = base.make_loader(data, "test", args.batch_size, world, rank, False)

    feature_columns = [
        SparseFeat("uid", n_users, embedding_dim=args.emb_dim),
        SparseFeat("iid", n_items, embedding_dim=args.emb_dim),
        DenseFeat("dense", dense_dim),
    ]
    raw = MMOE(
        dnn_feature_columns=feature_columns,
        num_experts=args.n_experts,
        expert_dnn_hidden_units=parse_ints(args.expert_hidden),
        gate_dnn_hidden_units=parse_ints(args.gate_hidden) if args.gate_hidden else (),
        tower_dnn_hidden_units=parse_ints(args.tower_hidden) if args.tower_hidden else (),
        l2_reg_dnn=0.0, l2_reg_embedding=0.0, dnn_dropout=args.dropout,
        dnn_activation=args.activation, init_std=args.init_std,
        seed=args.seed, task_types=("binary", "binary"), task_names=("ctr", "hr"),
        device=device)
    with torch.no_grad():
        raw.embedding_dict["uid"].weight[0].zero_()
        raw.embedding_dict["iid"].weight[0].zero_()
    model = MmoEV2Wrapper(raw, device).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    if rank == 0:
        print("[mmoev2] feature_index =", dict(raw.feature_index), flush=True)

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
                p_ctr, p_hr = model(batch)
            # DeepCTR 输出已 sigmoid，BCE on probability 在 autocast 下不安全，移至外部 fp32 计算
            loss = F.binary_cross_entropy(p_ctr.clamp(1e-7, 1 - 1e-7).float(), batch["ctr"])
            bce = F.binary_cross_entropy(p_hr.clamp(1e-7, 1 - 1e-7).float(), batch["hr"], reduction="none")
            loss = loss + args.aux_weight * (bce * batch["mask"]).sum() / batch["mask"].sum().clamp(min=1)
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
        summary = {"model": "mmoev2_deepctr_torch", "args": vars(args),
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
