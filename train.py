#!/usr/bin/env python3
"""DIN / MMoE 双卡 DDP 训练与评测（Amazon Books）。

用法：
  torchrun --nproc_per_node=2 train.py --model din --out-dir ../runs/din
  torchrun --nproc_per_node=2 train.py --model mmoe --out-dir ../runs/mmoe
  torchrun --nproc_per_node=2 train.py --model din_mmoe --out-dir ../runs/din_mmoe
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from models import build_model


def setup_ddp():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
    else:
        rank, local_rank, world = 0, 0, 1
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world


class RecDataset(Dataset):
    def __init__(self, data, split):
        self.uid = torch.from_numpy(data[f"{split}_uid"].astype(np.int64))
        self.iid = torch.from_numpy(data[f"{split}_iid"].astype(np.int64))
        self.hist = torch.from_numpy(data[f"{split}_hist"].astype(np.int64))
        self.ctr = torch.from_numpy(data[f"{split}_ctr"])
        self.hr = torch.from_numpy(data[f"{split}_hr"])
        self.mask = torch.from_numpy(data[f"{split}_mask"])
        self.dense = torch.from_numpy(data[f"{split}_dense"])

    def __len__(self):
        return len(self.ctr)

    def __getitem__(self, idx):
        return {"uid": self.uid[idx], "iid": self.iid[idx], "hist": self.hist[idx],
                "ctr": self.ctr[idx], "hr": self.hr[idx], "mask": self.mask[idx],
                "dense": self.dense[idx]}


def make_loader(data, split, batch_size, world, rank, shuffle):
    ds = RecDataset(data, split)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=shuffle) if world > 1 else None
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=(shuffle and world == 1),
                      num_workers=2, pin_memory=True, drop_last=False, persistent_workers=True)


def auc_score(y, p):
    """无 sklearn 依赖的 ROC-AUC（含并列秩平均）。"""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int((y > 0.5).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    s = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = (i + j + 1) / 2.0
        i = j
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def logloss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


@torch.no_grad()
def evaluate(model, loader, world, rank, device, with_aux):
    """收集各 rank 的预测到 rank0，计算全局精确 AUC/LogLoss。"""
    model.eval()
    ys, ps, hrs, hps, hms = [], [], [], [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch)
        ps.append(torch.sigmoid(logits[0].float()).cpu().numpy())
        ys.append(batch["ctr"].cpu().numpy())
        if with_aux:
            hrs.append(batch["hr"].cpu().numpy())
            hps.append(torch.sigmoid(logits[1].float()).cpu().numpy())
            hms.append(batch["mask"].cpu().numpy())
    payload = {"y": np.concatenate(ys), "p": np.concatenate(ps)}
    if with_aux:
        payload.update({"hr": np.concatenate(hrs), "hp": np.concatenate(hps), "hm": np.concatenate(hms)})
    if world > 1:
        gathered = [None] * world
        dist.gather_object(payload, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            return {}
        payload = {k: np.concatenate([g[k] for g in gathered]) for k in gathered[0]}
    y, p = payload["y"], payload["p"]
    res = {"auc": auc_score(y, p), "logloss": logloss(y, p), "n": int(len(y))}
    if with_aux:
        sel = payload["hm"] > 0.5
        if sel.sum() > 0:
            res["aux_auc"] = auc_score(payload["hr"][sel], payload["hp"][sel])
            res["aux_logloss"] = logloss(payload["hr"][sel], payload["hp"][sel])
    return res


def save_ckpt(out_dir, model, optimizer, scheduler, epoch, step, args, full=False):
    os.makedirs(out_dir, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    torch.save(raw.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    if full:
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "step": step}, os.path.join(out_dir, "train_state.pt"))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["din", "mmoe", "din_mmoe"], default="din")
    ap.add_argument("--data", default=os.path.join(root, "data/processed/dataset.npz"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux-weight", type=float, default=0.5, help="MMoE 辅助任务损失权重")
    ap.add_argument("--emb-dim", type=int, default=32)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, local_rank, world = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"[train] model={args.model} world={world} lr={args.lr} bs={args.batch_size} "
              f"epochs={args.epochs} emb={args.emb_dim} experts={args.n_experts}", flush=True)

    data = np.load(args.data)
    meta = json.load(open(os.path.join(os.path.dirname(args.data), "meta.json")))
    n_users, n_items, hist_len = meta["n_users"], meta["n_items"], meta["hist_len"]
    dense_dim = data["train_dense"].shape[1]
    with_aux = args.model in ("mmoe", "din_mmoe")

    train_loader = make_loader(data, "train", args.batch_size, world, rank, True)
    val_loader = make_loader(data, "val", args.batch_size, world, rank, False)
    test_loader = make_loader(data, "test", args.batch_size, world, rank, False)

    model = build_model(args.model, n_users, n_items, emb_dim=args.emb_dim, hist_len=hist_len,
                        dense_dim=dense_dim, n_experts=args.n_experts, n_tasks=2 if with_aux else 1).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-5)
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))))

    history = []
    best_auc = -1.0
    best_epoch = 0
    step = 0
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
                logits = model(batch)
                loss = F.binary_cross_entropy_with_logits(logits[0].float(), batch["ctr"])
                if with_aux:
                    bce = F.binary_cross_entropy_with_logits(logits[1].float(), batch["hr"], reduction="none")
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
            if rank == 0 and args.save_every and step % args.save_every == 0 and step < total_steps:
                save_ckpt(os.path.join(args.out_dir, f"step{step}"), model, optimizer, scheduler, epoch, step, args)

        # 无条件写 last（存档铁律）
        if rank == 0:
            save_ckpt(os.path.join(args.out_dir, "last"), model, optimizer, scheduler, epoch, step, args, full=True)
        val_res = evaluate(model, val_loader, world, rank, device, with_aux)
        if rank == 0:
            rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(win)) if win else None,
                   "val": val_res, "elapsed": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[eval] ep={epoch} val={json.dumps(val_res, ensure_ascii=False)}", flush=True)
            with open(os.path.join(args.out_dir, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if val_res.get("auc", -1) > best_auc:
                best_auc, best_epoch = val_res["auc"], epoch
                save_ckpt(os.path.join(args.out_dir, "best"), model, optimizer, scheduler, epoch, step, args)

    be = torch.tensor([best_epoch], dtype=torch.int32, device=device)
    if world > 1:
        dist.broadcast(be, src=0)
    best_epoch = int(be.item())

    test_res = evaluate(model, test_loader, world, rank, device, with_aux)
    test_best = test_res
    if best_epoch > 0 and best_epoch < args.epochs:
        # 所有 rank 同步加载 best，再一起做分布式评测（避免 gather_object 死锁）
        raw = model.module if hasattr(model, "module") else model
        raw.load_state_dict(torch.load(os.path.join(args.out_dir, "best", "model.pt"), map_location=device))
        test_best = evaluate(model, test_loader, world, rank, device, with_aux)
    if rank == 0:
        summary = {"model": args.model, "args": vars(args), "test_last": test_res,
                   "test_best": test_best, "best_epoch": best_epoch,
                   "history": history, "elapsed_sec": round(time.time() - t0, 1)}
        with open(os.path.join(args.out_dir, "results.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[done] test={json.dumps(test_res, ensure_ascii=False)} total={time.time()-t0:.0f}s", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
