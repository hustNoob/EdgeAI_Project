"""
数据加载与预处理模块
任务: SST-2 文本情感分析 (二分类: 正面/负面)
"""
import os

# 设置 HuggingFace 镜像 (国内网络加速)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import random
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer


class SST2Dataset(Dataset):
    """SST-2 情感分析数据集封装"""

    LABEL_MAP = {0: "negative", 1: "positive"}
    LABEL_MAP_CN = {0: "负面", 1: "正面"}

    def __init__(self, encodings: Dict, labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_sst2_raw(train_size: int = 2000, val_size: int = 400,
                  icl_pool_size: int = 200, seed: int = 42):
    """
    加载 SST-2 原始数据集并划分子集

    Returns:
        train_texts, train_labels: 训练集
        val_texts, val_labels: 验证集
        test_texts, test_labels: 测试集 (SST-2的validation全集)
        icl_pool: 用于 ICL 示例选取的样本池 [(text, label), ...]
    """
    ds = load_dataset("glue", "sst2")

    # SST-2 的 test 集无标签，所以用 validation 集作测试
    test_split = ds["validation"]
    test_texts = list(test_split["sentence"])
    test_labels = list(test_split["label"])

    # 从训练集中采样
    full_train = ds["train"].shuffle(seed=seed)

    # 先取出 ICL 样本池 (不参与训练)
    icl_data = full_train.select(range(icl_pool_size))
    icl_pool = list(zip(icl_data["sentence"], icl_data["label"]))

    # 剩余数据用于训练和验证
    remaining = full_train.select(range(icl_pool_size, len(full_train)))
    total_needed = train_size + val_size
    subset = remaining.select(range(min(total_needed, len(remaining))))

    train_split = subset.select(range(min(train_size, len(subset))))
    val_start = min(train_size, len(subset))
    val_split = subset.select(range(val_start, min(val_start + val_size, len(subset))))

    train_texts = list(train_split["sentence"])
    train_labels = list(train_split["label"])
    val_texts = list(val_split["sentence"])
    val_labels = list(val_split["label"])

    print(f"数据集加载完成:")
    print(f"  训练集: {len(train_texts)} 样本")
    print(f"  验证集: {len(val_texts)} 样本")
    print(f"  测试集: {len(test_texts)} 样本")
    print(f"  ICL样本池: {len(icl_pool)} 样本")

    return (train_texts, train_labels, val_texts, val_labels,
            test_texts, test_labels, icl_pool)


def build_dataloaders(tokenizer: AutoTokenizer,
                      train_texts: List[str], train_labels: List[int],
                      val_texts: List[str], val_labels: List[int],
                      test_texts: List[str], test_labels: List[int],
                      max_length: int = 128, batch_size: int = 32):
    """
    用 tokenizer 编码文本，构建 DataLoader

    Returns:
        train_loader, val_loader, test_loader
    """
    def encode(texts, labels):
        encodings = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt"
        )
        return SST2Dataset(encodings, labels)

    train_ds = encode(train_texts, train_labels)
    val_ds = encode(val_texts, val_labels)
    test_ds = encode(test_texts, test_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def select_icl_examples(icl_pool: List[Tuple[str, int]],
                        num_per_class: int = 2,
                        seed: int = 42) -> List[Tuple[str, int]]:
    """
    从ICL样本池中为每个类别选取固定数量的示例

    Returns:
        examples: [(text, label), ...] 按类别交替排列
    """
    rng = random.Random(seed)
    pos_samples = [(t, l) for t, l in icl_pool if l == 1]
    neg_samples = [(t, l) for t, l in icl_pool if l == 0]

    rng.shuffle(pos_samples)
    rng.shuffle(neg_samples)

    selected_pos = pos_samples[:num_per_class]
    selected_neg = neg_samples[:num_per_class]

    # 交替排列: neg, pos, neg, pos ...
    examples = []
    for n, p in zip(selected_neg, selected_pos):
        examples.append(n)
        examples.append(p)

    return examples
