#!/usr/bin/env python3
"""DIN (KDD 2018, Alibaba) 与 MMoE (KDD 2018, Google) 的 PyTorch 复现。

- DIN: User Interest Attention / Activation Unit，建模候选书与用户历史行为的相关性
- MMoE: K 个共享专家 + 每个任务独立门控，联合学习 CTR 与好评率两个任务
- DINMMoE: DIN 兴趣表征 + MMoE 多任务头（组合基线）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=None, last_act=False):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.PReLU(h)]
            d = h
        if out_dim is not None:
            layers.append(nn.Linear(d, out_dim))
            if last_act:
                layers.append(nn.PReLU(out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ActivationUnit(nn.Module):
    """DIN 论文中的 Activation Unit：对 (target, hist, target-hist, target*hist) 打分。"""
    def __init__(self, emb_dim, hidden=(64, 32)):
        super().__init__()
        self.mlp = MLP(4 * emb_dim, hidden, 1)

    def forward(self, tgt, hist, mask):
        # tgt: (B, d), hist: (B, L, d), mask: (B, L) bool
        B, L, d = hist.shape
        t = tgt.unsqueeze(1).expand(-1, L, -1)
        feat = torch.cat([t, hist, t - hist, t * hist], dim=-1).reshape(-1, 4 * d)
        scores = self.mlp(feat).view(B, L)  # (B, L)
        scores = scores.masked_fill(~mask, -1e9)
        # 全 PAD 行兜底（避免 softmax 全 -inf -> NaN）
        all_pad = mask.sum(dim=-1, keepdim=True) == 0
        scores = scores.masked_fill(all_pad, 0.0)
        w = F.softmax(scores, dim=-1) * mask.float()
        return w


class DIN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=32, hist_len=50, dense_dim=8,
                 mlp_hidden=(128, 64), attn_hidden=(64, 32), dropout=0.1, **kw):
        super().__init__()
        self.emb_dim = emb_dim
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0)
        self.item_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        self.attn = ActivationUnit(emb_dim, attn_hidden)
        in_dim = 4 * emb_dim + dense_dim
        self.mlp = MLP(in_dim, mlp_hidden, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        with torch.no_grad():
            self.user_emb.weight[0].zero_()
            self.item_emb.weight[0].zero_()

    def encode(self, batch):
        u = self.user_emb(batch["uid"])
        t = self.item_emb(batch["iid"])
        hist = batch["hist"]
        h = self.item_emb(hist)
        mask = hist != 0
        w = self.attn(t, h, mask)
        interest = torch.bmm(w.unsqueeze(1), h).squeeze(1)
        x = torch.cat([u, t, interest, t * interest, batch["dense"]], dim=-1)
        return self.dropout(x)

    def forward(self, batch):
        return [self.mlp(self.encode(batch)).squeeze(-1)]


class MMoE(nn.Module):
    """经典 MMoE：底层共享表征 -> K 专家 -> 每任务一个门控 -> 每任务一个 tower。"""
    def __init__(self, n_users, n_items, emb_dim=32, hist_len=50, dense_dim=8,
                 n_experts=4, n_tasks=2, expert_hidden=(128, 64), tower_hidden=(64, 32),
                 use_attention=False, dropout=0.1):
        super().__init__()
        self.n_experts = n_experts
        self.n_tasks = n_tasks
        self.use_attention = use_attention
        self.user_emb = nn.Embedding(n_users, emb_dim, padding_idx=0)
        self.item_emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
        if use_attention:
            self.attn = ActivationUnit(emb_dim)
        in_dim = (4 if use_attention else 2) * emb_dim + dense_dim
        self.input_norm = nn.LayerNorm(in_dim)
        self.experts = nn.ModuleList([MLP(in_dim, expert_hidden) for _ in range(n_experts)])
        expert_out = expert_hidden[-1]
        self.gates = nn.ModuleList([nn.Linear(in_dim, n_experts) for _ in range(n_tasks)])
        self.towers = nn.ModuleList([MLP(expert_out, tower_hidden, 1) for _ in range(n_tasks)])
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        with torch.no_grad():
            self.user_emb.weight[0].zero_()
            self.item_emb.weight[0].zero_()

    def encode(self, batch):
        u = self.user_emb(batch["uid"])
        t = self.item_emb(batch["iid"])
        parts = [u, t]
        if self.use_attention:
            hist = batch["hist"]
            h = self.item_emb(hist)
            w = self.attn(t, h, hist != 0)
            interest = torch.bmm(w.unsqueeze(1), h).squeeze(1)
            parts += [interest, t * interest]
        parts.append(batch["dense"])
        return self.dropout(self.input_norm(torch.cat(parts, dim=-1)))

    def forward(self, batch):
        x = self.encode(batch)  # (B, in_dim)
        e = torch.stack([expert(x) for expert in self.experts], dim=1)  # (B, K, d)
        outs = []
        for t in range(self.n_tasks):
            g = F.softmax(self.gates[t](x), dim=-1).unsqueeze(-1)  # (B, K, 1)
            v = (g * e).sum(dim=1)  # (B, d)
            outs.append(self.towers[t](v).squeeze(-1))
        return outs


def build_model(name, n_users, n_items, emb_dim=32, hist_len=50, dense_dim=8, **kw):
    if name == "din":
        return DIN(n_users, n_items, emb_dim, hist_len, dense_dim, **kw)
    if name == "mmoe":
        return MMoE(n_users, n_items, emb_dim, hist_len, dense_dim, use_attention=False, **kw)
    if name == "din_mmoe":
        return MMoE(n_users, n_items, emb_dim, hist_len, dense_dim, use_attention=True, **kw)
    raise ValueError(f"unknown model: {name}")
