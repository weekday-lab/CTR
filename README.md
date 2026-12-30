# Amazon Books 推荐算法复现：DIN / MMoE

项目路径（A 机）：`/data2/xulianming/amazon_books_rec/`

## 数据集
- **Amazon Reviews 2018 — Books v1.00**（官方数据集，约 20M 条评论，6.7GB TSV）
- 来源：`https://hf-mirror.com/datasets/drengskapur/amazon_reviews_us_Books_v1_00.tsv/resolve/main/amazon_reviews_us_Books_v1_00.tsv`（UCSD McAuley Lab 官方数据镜像；直连 `mcauley-lab.ucsd.edu` 仅 92KB/s，hf-mirror 约 6MB/s）
- 字段：`customer_id, product_id, star_rating, verified_purchase, review_date` 等

## 任务定义
按用户划分 train/val/test（8:1:1），用户内按时间排序构造历史序列（历史严格早于目标，无未来泄漏）：
- **历史行为**：目标交互之前最近 50 本书（时间倒序，右补 0）
- **任务 1（CTR）**：1 = 用户实际交互的候选书，0 = 同一时刻从热门书中采样的未交互负样本（1:1）
- **任务 2（好评率，MMoE 辅助任务）**：交互后是否 4/5 星，仅在正样本上计算 loss（mask 屏蔽负样本）
- **稠密特征（8 维）**：用户/物品频次、用户/物品平均评分、历史长度、历史平均评分、月份、用户交互总数（正负样本均可得，无标签泄漏）

## 模型
| 模型 | 核心机制 | 输出头 |
|---|---|---|
| `din` | DIN (KDD'18) Activation Unit：对 `[tgt, hist, tgt-hist, tgt*hist]` 用 PReLU MLP 打分，masked softmax 加权历史得到用户兴趣向量 | 单任务 CTR |
| `mmoe` | MMoE (KDD'18)：4 个专家 MLP + 2 个任务独立门控 + 2 个 tower | CTR + 好评率 |
| `din_mmoe` | DIN 兴趣表征 + MMoE 多任务头（组合基线） | CTR + 好评率 |

## 训练与复现
A 机双卡 L20，bf16 autocast，AdamW + cosine warmup，无条件写 `last`（含完整优化器状态），周期档 model-only。

```bash
cd /data2/xulianming/amazon_books_rec/code
PY=/home/ubuntu/miniconda3/envs/qwen3/bin/python
TORCHRUN=/home/ubuntu/miniconda3/envs/qwen3/bin/torchrun

# 1. 数据构建
$PY build_data.py --raw ../data/raw/amazon_reviews_us_Books_v1_00.tsv --out ../data/processed

# 2. 三模型双卡训练（顺序执行，避免抢显存）
for M in din mmoe din_mmoe; do
  $TORCHRUN --nproc_per_node=2 --master_port=29601 train.py \
    --model $M --data ../data/processed/dataset.npz \
    --out-dir ../runs/$M --epochs 8 --batch-size 512 --lr 8e-4 --aux-weight 0.5 --emb-dim 32
done
```

指标：ROC-AUC、LogLoss（自实现，无 sklearn 依赖），MMoE 系列额外报告 `aux_auc` / `aux_logloss`；结果写入各 run 目录下 `results.json`。

## 代码文件
- `build_data.py`：TSV 流式解析、5-core 过滤、用户序列构建、正负样本与统计特征
- `models.py`：`DIN` / `MMoE` / `DINMMoE` PyTorch 实现
- `train.py`：双卡 DDP 训练、val/test 评测、checkpoint 存档
- `run_all.sh`：一键全流程
