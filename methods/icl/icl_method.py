"""
方法一: 上下文学习 (In-Context Learning, ICL)

核心思路:
  云端 Qwen 大模型通过 few-shot prompt 对文本做情感分类，
  然后将分类结果作为伪标签（pseudo-labels）迁移给端侧 TinyBERT，
  端侧模型用这些伪标签进行训练，从而获得大模型的分类能力。

实验流程:
  1. 直接用 ICL 在测试集上评估 Qwen 的分类能力 (云端推理)
  2. 用 ICL 为训练集标注伪标签 (知识迁移)
  3. 端侧 TinyBERT 用伪标签训练并在测试集评估 (ICL增强后的端侧模型)
"""
import os
import sys
from typing import List, Tuple, Dict

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.cloud.qwen_client import QwenClient
from models.edge.tinybert import load_edge_model, train_baseline, evaluate
from utils.data_loader import SST2Dataset, select_icl_examples


def run_icl_cloud_inference(client: QwenClient,
                            icl_examples: List[Tuple[str, int]],
                            test_texts: List[str],
                            test_labels: List[int],
                            max_samples: int = 200) -> Dict:
    """
    步骤1: 云端 Qwen ICL 直接推理

    在测试集子集上评估大模型 few-shot 分类能力
    """
    print("\n" + "=" * 60)
    print("步骤1: 云端 Qwen ICL 直接推理")
    print("=" * 60)

    # 取子集评估（节省 API 调用）
    eval_texts = test_texts[:max_samples]
    eval_labels = test_labels[:max_samples]

    print(f"ICL 示例数: {len(icl_examples)}")
    print(f"评估样本数: {len(eval_texts)}")
    print(f"模型: {client.model_name}")

    result = client.classify_batch(icl_examples, eval_texts, eval_labels, verbose=True)

    print(f"\n云端 ICL 推理结果:")
    print(f"  准确率: {result['accuracy']:.2f}%")
    print(f"  API调用: {result['total_calls']} 次")
    print(f"  Token消耗: {result['total_tokens']}")

    return result


def run_icl_knowledge_transfer(client: QwenClient,
                               icl_examples: List[Tuple[str, int]],
                               labeled_texts: List[str],
                               labeled_labels: List[int],
                               unlabeled_texts: List[str],
                               unlabeled_labels: List[int],
                               val_texts: List[str],
                               val_labels: List[int],
                               test_texts: List[str],
                               test_labels: List[int],
                               edge_model_name: str,
                               device: torch.device,
                               num_epochs: int = 5,
                               batch_size: int = 32,
                               max_length: int = 128,
                               learning_rate: float = 2e-5) -> Dict:
    """
    步骤2+3: ICL 知识迁移 → 混合训练

    云端 Qwen 为未标注数据生成伪标签，
    端侧 TinyBERT 用 少量真实标注 + 大量伪标签 混合训练
    """
    print("\n" + "=" * 60)
    print("步骤2: 云端生成伪标签 (ICL 知识迁移)")
    print("=" * 60)

    # 对未标注数据生成伪标签
    pseudo_texts = unlabeled_texts
    pseudo_labels = client.generate_soft_labels(icl_examples, pseudo_texts, verbose=True)

    # 过滤无效标签
    valid_pseudo_texts = []
    valid_pseudo_labels = []
    for t, l in zip(pseudo_texts, pseudo_labels):
        if l != -1:
            valid_pseudo_texts.append(t)
            valid_pseudo_labels.append(l)

    print(f"有效伪标签: {len(valid_pseudo_texts)}/{len(pseudo_texts)}")

    # 计算伪标签与真实标签的一致性 (评估云端标注质量)
    agreement = sum(1 for i in range(len(pseudo_labels))
                    if i < len(unlabeled_labels) and pseudo_labels[i] == unlabeled_labels[i] and pseudo_labels[i] != -1)
    valid_count = sum(1 for l in pseudo_labels if l != -1)
    pseudo_accuracy = 100.0 * agreement / max(valid_count, 1)
    if valid_count > 0:
        print(f"伪标签与真实标签一致率: {pseudo_accuracy:.1f}%")

    # 步骤3: 混合训练 (少量真实标注 + 大量伪标签)
    print("\n" + "=" * 60)
    print("步骤3: 端侧 TinyBERT 混合训练 (真实标注 + 伪标签)")
    print("=" * 60)

    # 合并: 真实标注数据 + 伪标签数据
    combined_texts = list(labeled_texts) + valid_pseudo_texts
    combined_labels = list(labeled_labels) + valid_pseudo_labels
    total_train_count = len(combined_texts)

    print(f"  真实标注: {len(labeled_texts)} 条")
    print(f"  云端伪标签: {len(valid_pseudo_texts)} 条")
    print(f"  合计训练: {total_train_count} 条")

    model, tokenizer = load_edge_model(edge_model_name, num_labels=2)

    # 用混合数据构建训练集
    from utils.data_loader import build_dataloaders
    train_loader, val_loader, test_loader = build_dataloaders(
        tokenizer, combined_texts, combined_labels,
        val_texts, val_labels, test_texts, test_labels,
        max_length=max_length, batch_size=batch_size
    )

    history = train_baseline(
        model, train_loader, val_loader, device,
        num_epochs=num_epochs, learning_rate=learning_rate
    )

    # 测试集评估
    test_result = evaluate(model, test_loader, device)

    print(f"\nICL增强后的端侧模型测试结果:")
    print(f"  测试准确率: {test_result['accuracy']:.2f}%")
    print(f"  训练数据: {len(labeled_texts)}条真实 + {len(valid_pseudo_texts)}条伪标签 = {total_train_count}条")

    return {
        "pseudo_label_count": len(valid_pseudo_texts),
        "pseudo_label_accuracy": pseudo_accuracy,
        "total_train_count": total_train_count,
        "train_history": history,
        "test_accuracy": test_result["accuracy"],
        "test_loss": test_result["loss"],
        "model": model,
        "tokenizer": tokenizer,
        # 返回有效伪标签数据, 供 ICL+LoRA 复用
        "pseudo_texts": valid_pseudo_texts,
        "pseudo_labels": valid_pseudo_labels,
    }
