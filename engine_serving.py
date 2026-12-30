#!/usr/bin/env python3
"""Amazon Books 高并发在线排序推理引擎（_serving）。

设计要点：
  - 统一加载 5 个最佳权重：din_v5 / dinv2 / mmoe_v5 / mmoev2 / din_mmoe_v5
  - 内存特征表：从 dataset.npz 构建 user_hist / user_dense_base / item_dense，O(1) 查表
  - 动态批处理：asyncio 请求入队 -> 独立 GPU 推理线程凑批（max_batch / batch_wait_ms）
    一次 forward 同时跑多个模型，共享输入张量，不阻塞 HTTP event loop
  - 快速排序：np.argpartition 做 top-K 部分选择（O(n)），再对 top-K 精确排序（O(k log k)）
"""
import asyncio
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
from contextlib import nullcontext


def _autocast(device):
    """GPU 上走 bf16 autocast，CPU 上为无操作（便于本地复现/冒烟）。"""
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as base_train  # 仅复用模型构建，不触发训练
from models import build_model

try:
    import sklearn.metrics  # noqa: F401
except ImportError:
    # DeepCTR 的 basemodel 顶层 import sklearn.metrics；推理只调 forward，不调 fit，
    # 无 sklearn 的轻量环境（如本地 CPU）用占位模块兜底，已安装时走真实库。
    import types
    _sk = types.ModuleType("sklearn")
    _met = types.ModuleType("sklearn.metrics")
    _met.__getattr__ = lambda _name: (lambda *a, **k: None)
    _sk.metrics = _met
    sys.modules["sklearn"] = _sk
    sys.modules["sklearn.metrics"] = _met

try:
    import requests  # noqa: F401
except ImportError:
    # DeepCTR utils 顶层 import requests 仅用于后台版本检查；离线/轻量环境用占位兜底
    import types
    _rq = types.ModuleType("requests")
    _rq.codes = types.SimpleNamespace(ok=200)
    _rq.get = lambda *a, **k: types.SimpleNamespace(status_code=0, text="{}")
    sys.modules["requests"] = _rq

THIRD_PARTY = os.environ.get("DEEPCTR_ROOT", os.path.join(os.path.dirname(HERE), "third_party", "DeepCTR-Torch"))
sys.path.insert(0, THIRD_PARTY)
from deepctr_torch.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from deepctr_torch.models.din import DIN as DeepCTR_DIN
from deepctr_torch.models.multitask.mmoe import MMOE as DeepCTR_MMOE

MODEL_NAMES = ("din_v5", "dinv2", "mmoe_v5", "mmoev2", "din_mmoe_v5")

CKPTS = {
    "din_v5": "runs5/din/best/model.pt",
    "dinv2": "runs_dinv2/norm/best/model.pt",
    "mmoe_v5": "runs5/mmoe/best/model.pt",
    "mmoev2": "runs_mmoev2/default/best/model.pt",
    "din_mmoe_v5": "runs5/din_mmoe/best/model.pt",
}


class FeatureStore:
    """O(1) 内存特征查表，语义与 build_data.py 的 dense 组装完全一致。"""

    def __init__(self, npz_path):
        data = np.load(npz_path)
        meta = json.load(open(os.path.join(os.path.dirname(npz_path), "meta.json")))
        self.n_users = meta["n_users"]
        self.n_items = meta["n_items"]
        self.hist_len = meta["hist_len"]

        self.user_hist = np.zeros((self.n_users, self.hist_len), dtype=np.int32)
        self.user_dense = np.zeros((self.n_users, 8), dtype=np.float32)
        self.item_dense = np.zeros((self.n_items, 2), dtype=np.float32)  # (热度, 物品均分)
        self.user_seen = np.zeros(self.n_users, dtype=bool)
        self.item_seen = np.zeros(self.n_items, dtype=bool)

        for split in ("train", "val", "test"):
            uid = data[f"{split}_uid"]
            iid = data[f"{split}_iid"]
            hist = data[f"{split}_hist"]
            dense = data[f"{split}_dense"]
            new_u = ~self.user_seen[uid]
            if new_u.any():
                self.user_hist[uid[new_u]] = hist[new_u]
                ud = dense[new_u].copy()
                ud[:, 1] = 0.0
                ud[:, 3] = 0.0
                self.user_dense[uid[new_u]] = ud
                self.user_seen[uid[new_u]] = True
            new_i = ~self.item_seen[iid]
            if new_i.any():
                self.item_dense[iid[new_i], 0] = dense[new_i, 1]
                self.item_dense[iid[new_i], 1] = dense[new_i, 3]
                self.item_seen[iid[new_i]] = True

    def make_batch(self, uids, iids):
        """按 (uid, iid) 组装 hist(B,50) 与 dense(B,8)。"""
        u = np.asarray(uids, dtype=np.int64)
        i = np.asarray(iids, dtype=np.int64)
        dense = self.user_dense[u].copy()
        dense[:, 1] = self.item_dense[i, 0]
        dense[:, 3] = self.item_dense[i, 1]
        return u, i, self.user_hist[u].astype(np.int64), dense


class TorchModelWrapper(torch.nn.Module):
    """自研 DIN / MMoE / DIN+MMoE 包装：输出 CTR 概率。"""
    def __init__(self, raw, device):
        super().__init__()
        self.raw = raw
        self.device = device

    def forward(self, batch):
        with _autocast(self.device):
            logits = self.raw(batch)
        return torch.sigmoid(logits[0].float())


class DeepCTRModelWrapper(torch.nn.Module):
    """DeepCTR DIN / MMOE 包装：输出 CTR 概率（PredictionLayer 已 sigmoid）。"""
    def __init__(self, raw, device, with_hist):
        super().__init__()
        self.raw = raw
        self.device = device
        self.with_hist = with_hist
        self.field_map = {
            "uid": ("uid", 1), "iid": ("iid", 1), "dense": ("dense", None),
            "hist_iid": ("hist", None), "hist_len": ("hist_len", None),
        }

    def pack_x(self, batch):
        cols = []
        for name, (start, end) in self.raw.feature_index.items():
            key, exp = self.field_map[name]
            if key == "hist_len":
                col = (batch["hist"] != 0).sum(dim=1, keepdim=True).float()
            elif exp == 1:
                col = batch[key].unsqueeze(1).float()
            else:
                col = batch[key].float()
            assert col.shape[1] == end - start, (name, col.shape, start, end)
            cols.append(col)
        return torch.cat(cols, dim=1).to(self.device)

    def forward(self, batch):
        with _autocast(self.device):
            out = self.raw(self.pack_x(batch))
        return out[:, 0].float() if out.ndim == 2 else out.squeeze(-1).float()


def _strip_raw_prefix(sd):
    """DinV2/MmoEV2 训练时保存的是 Wrapper.state_dict()，key 带 raw. 前缀。"""
    return {k[4:] if k.startswith("raw.") else k: v for k, v in sd.items()}


def _load_raw_models(root, device, n_users, n_items, dense_dim, hist_len):
    models = {}

    # 1) 自研 DIN v5
    m = build_model("din", n_users, n_items, emb_dim=32, hist_len=hist_len,
                    dense_dim=dense_dim, n_tasks=1)
    m.load_state_dict(torch.load(os.path.join(root, CKPTS["din_v5"]), map_location=device))
    models["din_v5"] = TorchModelWrapper(m.to(device).eval(), device)

    # 2) 自研 MMoE v5
    m = build_model("mmoe", n_users, n_items, emb_dim=32, hist_len=hist_len,
                    dense_dim=dense_dim, n_experts=4, n_tasks=2)
    m.load_state_dict(torch.load(os.path.join(root, CKPTS["mmoe_v5"]), map_location=device))
    models["mmoe_v5"] = TorchModelWrapper(m.to(device).eval(), device)

    # 3) 自研 DIN+MMoE v5
    m = build_model("din_mmoe", n_users, n_items, emb_dim=32, hist_len=hist_len,
                    dense_dim=dense_dim, n_experts=4, n_tasks=2)
    m.load_state_dict(torch.load(os.path.join(root, CKPTS["din_mmoe_v5"]), map_location=device))
    models["din_mmoe_v5"] = TorchModelWrapper(m.to(device).eval(), device)

    # 4) DinV2（DeepCTR-Torch DIN，att_weight_normalization=True）
    fc = [
        SparseFeat("uid", n_users, embedding_dim=32),
        SparseFeat("iid", n_items, embedding_dim=32),
        DenseFeat("dense", dense_dim),
        VarLenSparseFeat(SparseFeat("hist_iid", n_items, embedding_dim=32, embedding_name="iid"),
                         maxlen=hist_len, length_name="hist_len"),
    ]
    raw = DeepCTR_DIN(fc, ["iid"], dnn_hidden_units=(128, 64), dnn_activation="relu",
                      att_hidden_size=(64, 32), att_activation="Dice",
                      att_weight_normalization=True, l2_reg_dnn=0.0,
                      l2_reg_embedding=0.0, dnn_dropout=0.0, init_std=0.0001,
                      seed=42, device=device)
    with torch.no_grad():
        raw.embedding_dict["iid"].weight[0].zero_()
        raw.embedding_dict["uid"].weight[0].zero_()
    raw.load_state_dict(_strip_raw_prefix(torch.load(os.path.join(root, CKPTS["dinv2"]), map_location=device)))
    models["dinv2"] = DeepCTRModelWrapper(raw.to(device).eval(), device, with_hist=True)

    # 5) MmoEV2（DeepCTR-Torch MMOE 官方默认）
    fc2 = [
        SparseFeat("uid", n_users, embedding_dim=32),
        SparseFeat("iid", n_items, embedding_dim=32),
        DenseFeat("dense", dense_dim),
    ]
    raw2 = DeepCTR_MMOE(fc2, num_experts=3, expert_dnn_hidden_units=(256, 128),
                        gate_dnn_hidden_units=(64,), tower_dnn_hidden_units=(64,),
                        l2_reg_dnn=0.0, l2_reg_embedding=0.0, dnn_dropout=0,
                        dnn_activation="relu", init_std=0.0001, seed=42,
                        task_types=("binary", "binary"), task_names=("ctr", "hr"),
                        device=device)
    with torch.no_grad():
        raw2.embedding_dict["uid"].weight[0].zero_()
        raw2.embedding_dict["iid"].weight[0].zero_()
    raw2.load_state_dict(_strip_raw_prefix(torch.load(os.path.join(root, CKPTS["mmoev2"]), map_location=device)))
    models["mmoev2"] = DeepCTRModelWrapper(raw2.to(device).eval(), device, with_hist=False)
    return models


class RankingEngine:
    """动态批处理 + 独立 GPU 推理线程。"""

    def __init__(self, root, npz_path, device="cuda:1", max_batch=1024, batch_wait_ms=2.0):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_num_threads(2)
        self.store = FeatureStore(npz_path)
        self.models = _load_raw_models(root, self.device, self.store.n_users,
                                       self.store.n_items, 8, self.store.hist_len)
        self.max_batch = max_batch
        self.batch_wait = batch_wait_ms / 1000.0
        self.q = queue.Queue()
        self.loop = asyncio.get_running_loop()
        self.stats_lock = threading.Lock()
        self.stats = {"requests": 0, "batches": 0, "items": 0, "infer_sec": 0.0}
        self._thread = threading.Thread(target=self._worker, name="gpu-infer", daemon=True)
        self._thread.start()

    def submit(self, uids, iids, wanted_models):
        """提交一对多（同 uid，多 iid）打分任务，返回 asyncio.Future[dict[str, ndarray]]。"""
        u, i, h, d = self.store.make_batch(uids, iids)
        fut = self.loop.create_future()
        self.q.put((u, i, h, d, tuple(wanted_models), fut))
        return fut

    def _worker(self):
        while True:
            first = self.q.get()
            items = [first]
            deadline = time.perf_counter() + self.batch_wait
            while len(items) < self.max_batch:
                try:
                    item = self.q.get(timeout=max(0.0, deadline - time.perf_counter()))
                    items.append(item)
                except queue.Empty:
                    break
            u = np.concatenate([it[0] for it in items])
            i = np.concatenate([it[1] for it in items])
            h = np.concatenate([it[2] for it in items])
            d = np.concatenate([it[3] for it in items])
            wanted = set()
            for it in items:
                wanted.update(it[4])
            tensors = {
                "uid": torch.from_numpy(u).to(self.device, non_blocking=True),
                "iid": torch.from_numpy(i).to(self.device, non_blocking=True),
                "hist": torch.from_numpy(h).to(self.device, non_blocking=True),
                "dense": torch.from_numpy(d).to(self.device, non_blocking=True),
            }
            t0 = time.perf_counter()
            scores = {}
            with torch.inference_mode():
                for name in wanted:
                    scores[name] = self.models[name](tensors).cpu().numpy()
            infer_sec = time.perf_counter() - t0
            with self.stats_lock if hasattr(self, "stats_lock") else _NULL_LOCK:
                self.stats["requests"] += len(items)
                self.stats["batches"] += 1
                self.stats["items"] += len(u)
                self.stats["infer_sec"] += infer_sec
            off = 0
            results = []
            for it in items:
                n = len(it[0])
                res = {name: scores[name][off:off + n] for name in it[4]}
                off += n
                results.append((it[5], res))
            self.loop.call_soon_threadsafe(self._deliver, results)

    def _deliver(self, results):
        for fut, res in results:
            if not fut.done():
                fut.set_result(res)


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_NULL_LOCK = _NullLock()


def topk_fast(scores, k):
    """top-K 快速选择：argpartition O(n) + 局部排序 O(k log k)。"""
    arr = np.asarray(scores, dtype=np.float32)
    k = min(int(k), len(arr))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(-arr, k - 1)[:k]
    return idx[np.argsort(-arr[idx])]
