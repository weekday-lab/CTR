#!/bin/bash
# Amazon Books 上的 DIN / MMoE 复现全流程（A 机双卡 L20）
set -e
R=/data2/xulianming/amazon_books_rec
cd "$R/code"
PY=/home/ubuntu/miniconda3/envs/qwen3/bin/python
TORCHRUN=/home/ubuntu/miniconda3/envs/qwen3/bin/torchrun

# 1) 数据构建（原始 TSV -> 序列 CTR 样本）
$PY build_data.py --raw "$R/data/raw/amazon_reviews_us_Books_v1_00.tsv" --out "$R/data/processed"

# 2) 三个模型顺序双卡训练（每次独占双卡，避免互相抢显存）
for M in din mmoe din_mmoe; do
  echo "=== 训练 $M ==="
  $TORCHRUN --nproc_per_node=2 --master_port=29601 train.py \
    --model "$M" --data "$R/data/processed/dataset.npz" \
    --out-dir "$R/runs/$M" --epochs 8 --batch-size 512 --lr 8e-4 --aux-weight 0.5 --emb-dim 32
done
echo "=== 全部完成 ==="
