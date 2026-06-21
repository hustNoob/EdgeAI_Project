"""
方法二: 参数高效微调 (Parameter-Efficient Fine-Tuning, PEFT)
具体方法: LoRA (Low-Rank Adaptation)

核心思路:
  冻结端侧 TinyBERT 的大部分预训练参数，
  仅在 Attention 层的 Query/Value 投影矩阵上添加低秩分解的可训练参数，
  以极少的训练参数量实现高效的任务适配。

  对比基线 (全参数微调) 展示 LoRA 的优势:
  - 更少的可训练参数 (通常 < 1%)
  - 更快的训练速度
  - 接近甚至匹配全参数微调的效果
"""
import os
import sys
from typing import Dict

import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, TaskType

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.edge.tinybert import load_edge_model, train_baseline, evaluate


def apply_lora(model, r: int = 8, lora_alpha: int = 16,
               lora_dropout: float = 0.1,
               target_modules: list = None) -> object:
    """
    在 TinyBERT 上应用 LoRA

    Args:
        model: 预训练的 TinyBERT 分类模型
        r: LoRA 秩 (低秩分解维度)
        lora_alpha: 缩放因子
        lora_dropout: Dropout 比率
        target_modules: 要做 LoRA 的模块名

    Returns:
        peft_model: 带有 LoRA 适配器的模型
    """
    if target_modules is None:
        target_modules = ["query", "value"]

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none"
    )

    peft_model = get_peft_model(model, lora_config)
    return peft_model


def print_lora_info(peft_model):
    """打印 LoRA 模型的参数信息"""
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"LoRA 模型参数信息:")
    print(f"  总参数量: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"  可训练参数: {trainable_params:,} ({trainable_params / 1e6:.4f}M)")
    print(f"  冻结参数: {frozen_params:,}")
    print(f"  可训练占比: {100. * trainable_params / total_params:.2f}%")

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_ratio": 100. * trainable_params / total_params
    }


def run_lora_finetuning(train_loader: DataLoader,
                        val_loader: DataLoader,
                        test_loader: DataLoader,
                        edge_model_name: str,
                        device: torch.device,
                        lora_r: int = 8,
                        lora_alpha: int = 16,
                        lora_dropout: float = 0.1,
                        target_modules: list = None,
                        num_epochs: int = 5,
                        learning_rate: float = 2e-4,
                        weight_decay: float = 0.01,
                        warmup_ratio: float = 0.1,
                        log_interval: int = 50) -> Dict:
    """
    执行 LoRA 参数高效微调实验

    Returns:
        包含训练历史、测试结果、参数统计的字典
    """
    print("\n" + "=" * 60)
    print("LoRA 参数高效微调")
    print("=" * 60)

    # 加载基础模型
    model, tokenizer = load_edge_model(edge_model_name, num_labels=2)

    # 应用 LoRA
    peft_model = apply_lora(
        model, r=lora_r, lora_alpha=lora_alpha,
        lora_dropout=lora_dropout, target_modules=target_modules
    )

    param_info = print_lora_info(peft_model)

    # 训练
    history = train_baseline(
        peft_model, train_loader, val_loader, device,
        num_epochs=num_epochs, learning_rate=learning_rate,
        weight_decay=weight_decay, warmup_ratio=warmup_ratio,
        log_interval=log_interval
    )

    # 测试
    test_result = evaluate(peft_model, test_loader, device)

    print(f"\nLoRA 微调测试结果:")
    print(f"  测试准确率: {test_result['accuracy']:.2f}%")
    print(f"  仅用 {param_info['trainable_ratio']:.2f}% 参数训练")

    return {
        "param_info": param_info,
        "train_history": history,
        "test_accuracy": test_result["accuracy"],
        "test_loss": test_result["loss"],
        "model": peft_model,
        "tokenizer": tokenizer
    }
