"""
端侧小模型模块 - TinyBERT-4L

职责:
1. 提供端侧轻量级情感分类模型
2. 支持 LoRA 参数高效微调
3. 提供基线训练和评估功能
"""
import os

# 设置 HuggingFace 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm


def load_edge_model(model_name: str = "huawei-noah/TinyBERT_General_4L_312D",
                    num_labels: int = 2):
    """
    加载端侧 TinyBERT 模型和 tokenizer

    Returns:
        model, tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    return model, tokenizer


def train_epoch(model: nn.Module, dataloader: DataLoader,
                optimizer, scheduler, device: torch.device,
                log_interval: int = 50) -> float:
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

        if log_interval > 0 and (batch_idx + 1) % log_interval == 0:
            avg = total_loss / num_batches
            print(f"    Batch {batch_idx + 1}: loss={avg:.4f}")

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model: nn.Module, dataloader: DataLoader,
             device: torch.device) -> Dict[str, float]:
    """评估模型，返回准确率和损失"""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()
        num_batches += 1

        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return {
        "accuracy": 100.0 * correct / max(total, 1),
        "loss": total_loss / max(num_batches, 1),
        "correct": correct,
        "total": total
    }


def train_baseline(model: nn.Module, train_loader: DataLoader,
                   val_loader: DataLoader, device: torch.device,
                   num_epochs: int = 5, learning_rate: float = 2e-5,
                   weight_decay: float = 0.01, warmup_ratio: float = 0.1,
                   log_interval: int = 50) -> Dict:
    """
    基线全参数微调训练

    Returns:
        训练历史 {"train_losses": [...], "val_accs": [...], "best_acc": float}
    """
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history = {"train_losses": [], "val_accs": [], "best_acc": 0.0}

    for epoch in range(num_epochs):
        print(f"\n  Epoch {epoch + 1}/{num_epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, log_interval)
        val_result = evaluate(model, val_loader, device)

        history["train_losses"].append(train_loss)
        history["val_accs"].append(val_result["accuracy"])

        if val_result["accuracy"] > history["best_acc"]:
            history["best_acc"] = val_result["accuracy"]

        print(f"  Train Loss: {train_loss:.4f} | Val Acc: {val_result['accuracy']:.2f}% "
              f"(Best: {history['best_acc']:.2f}%)")

    return history
