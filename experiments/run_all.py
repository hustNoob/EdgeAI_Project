"""
=================================================================
基于云端协同的端侧小模型能力增强 - 主实验脚本 (2×2 因子实验)

毕设题目: 基于云端协同的端侧小模型能力增强方法研究
任务: 文本情感分析 (SST-2)
云端: Qwen2-7B-Instruct (阿里云百炼 API)
端侧: TinyBERT-4L (14M参数)

2×2 实验设计:
                    全参数微调           LoRA参数高效微调
  无云端协同     实验1: 基线            实验2: LoRA-only
  有云端协同     实验3: ICL知识迁移      实验4: ICL+LoRA
=================================================================
"""
import os
import sys
import json
import time
from datetime import datetime

# 设置 HuggingFace 镜像 (国内网络加速)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from utils.helpers import load_config, set_seed, get_device, count_parameters, format_params, save_results, measure_inference_time
from utils.data_loader import load_sst2_raw, build_dataloaders, select_icl_examples
from models.edge.tinybert import load_edge_model, train_baseline, evaluate
from models.cloud.qwen_client import QwenClient
from methods.icl.icl_method import run_icl_cloud_inference, run_icl_knowledge_transfer
from methods.peft.lora_method import run_lora_finetuning


# ============================================================
#  实验1: 基线 - 全参数微调, 仅 200 条标注, 无云端协同
# ============================================================
def run_experiment_baseline(config, labeled_train_loader, val_loader, test_loader,
                            device, tokenizer, labeled_size) -> dict:
    """实验1: 端侧基线 (少量标注数据全参数微调, 无云端协同)"""
    print("\n" + "#" * 60)
    print("#  实验1: 基线 - TinyBERT 全参数微调")
    print(f"#  (仅 {labeled_size} 条标注数据, 无云端协同)")
    print("#" * 60)

    model, _ = load_edge_model(config["edge"]["model_name"], config["edge"]["num_labels"])
    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    print(f"模型: {config['edge']['model_name']}")
    print(f"训练数据: {labeled_size} 条 (端侧少量标注)")
    print(f"总参数量: {format_params(total_params)}")
    print(f"可训练参数: {format_params(trainable_params)} (100%)")

    start_time = time.time()
    history = train_baseline(
        model, labeled_train_loader, val_loader, device,
        num_epochs=config["training"]["num_epochs"],
        learning_rate=config["training"]["baseline_lr"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        log_interval=config["experiment"]["log_interval"]
    )
    train_time = time.time() - start_time

    test_result = evaluate(model, test_loader, device)

    save_dir = os.path.join(PROJECT_ROOT, config["experiment"]["save_dir"])
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "baseline_model.pth"))

    print(f"\n{'=' * 40}")
    print(f"基线模型测试准确率: {test_result['accuracy']:.2f}%")
    print(f"训练数据量: {labeled_size} 条")
    print(f"训练耗时: {train_time:.1f}s")
    print(f"{'=' * 40}")

    return {
        "test_accuracy": test_result["accuracy"],
        "test_loss": test_result["loss"],
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio": 100.0,
        "train_time_sec": train_time,
        "train_data_size": labeled_size,
        "train_history": history,
    }


# ============================================================
#  实验2: LoRA-only - LoRA微调, 仅 200 条标注, 无云端协同
# ============================================================
def run_experiment_lora_only(config, labeled_train_loader, val_loader, test_loader,
                             device, labeled_size) -> dict:
    """实验2: LoRA参数高效微调 (同样仅少量标注数据, 无云端协同)"""
    print("\n" + "#" * 60)
    print("#  实验2: LoRA-only - TinyBERT + LoRA 参数高效微调")
    print(f"#  (仅 {labeled_size} 条标注数据, 无云端协同)")
    print("#" * 60)

    lora_cfg = config["lora"]

    start_time = time.time()
    lora_result = run_lora_finetuning(
        labeled_train_loader, val_loader, test_loader,
        edge_model_name=config["edge"]["model_name"],
        device=device,
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        num_epochs=config["training"]["lora_num_epochs"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        log_interval=config["experiment"]["log_interval"]
    )
    train_time = time.time() - start_time

    save_dir = os.path.join(PROJECT_ROOT, config["experiment"]["save_dir"])
    os.makedirs(save_dir, exist_ok=True)
    lora_result["model"].save_pretrained(os.path.join(save_dir, "lora_only_model"))

    print(f"\n{'=' * 40}")
    print(f"LoRA-only 测试准确率: {lora_result['test_accuracy']:.2f}%")
    print(f"训练数据量: {labeled_size} 条 (与基线相同)")
    print(f"可训练参数占比: {lora_result['param_info']['trainable_ratio']:.2f}%")
    print(f"训练耗时: {train_time:.1f}s")
    print(f"{'=' * 40}")

    return {
        "test_accuracy": lora_result["test_accuracy"],
        "test_loss": lora_result["test_loss"],
        "total_params": lora_result["param_info"]["total_params"],
        "trainable_params": lora_result["param_info"]["trainable_params"],
        "trainable_ratio": lora_result["param_info"]["trainable_ratio"],
        "train_time_sec": train_time,
        "train_data_size": labeled_size,
        "train_history": lora_result["train_history"],
        "lora_config": {
            "r": lora_cfg["r"],
            "alpha": lora_cfg["lora_alpha"],
            "target_modules": lora_cfg["target_modules"]
        },
    }


# ============================================================
#  实验3: ICL - 云端伪标签 + 全参数微调 (有云端协同)
# ============================================================
def run_experiment_icl(config, labeled_texts, labeled_labels,
                       unlabeled_texts, unlabeled_labels,
                       val_texts, val_labels, test_texts, test_labels,
                       icl_pool, device) -> dict:
    """实验3: ICL 云端知识迁移 + 全参数微调"""
    print("\n" + "#" * 60)
    print("#  实验3: ICL - 云端伪标签 + 端侧全参数微调")
    print(f"#  ({len(labeled_texts)} 条真实标注 + 云端伪标签, 有云端协同)")
    print("#" * 60)

    # 初始化云端客户端
    cloud_cfg = config["cloud"]
    client = QwenClient(
        api_key=cloud_cfg["api_key"],
        model_name=cloud_cfg["model_name"],
        temperature=cloud_cfg["temperature"],
        max_tokens=cloud_cfg["max_tokens"],
        batch_delay=cloud_cfg["batch_delay"]
    )

    # 选取 ICL 示例
    icl_examples = select_icl_examples(
        icl_pool, num_per_class=cloud_cfg["icl_num_examples"] // 2
    )
    print(f"\nICL 示例:")
    for text, label in icl_examples:
        label_name = "positive" if label == 1 else "negative"
        print(f"  [{label_name}] {text[:60]}...")

    print(f"\n端侧已有标注: {len(labeled_texts)} 条")
    print(f"待云端标注数据: {len(unlabeled_texts)} 条")

    # 步骤1: 云端 ICL 直接推理 (展示大模型分类能力)
    start_time = time.time()
    icl_direct_result = run_icl_cloud_inference(
        client, icl_examples, test_texts, test_labels,
        max_samples=200
    )
    cloud_inference_time = time.time() - start_time

    # 步骤2+3: 知识迁移 + 全参数微调混合训练
    start_time = time.time()
    transfer_result = run_icl_knowledge_transfer(
        client, icl_examples,
        labeled_texts, labeled_labels,
        unlabeled_texts, unlabeled_labels,
        val_texts, val_labels,
        test_texts, test_labels,
        edge_model_name=config["edge"]["model_name"],
        device=device,
        num_epochs=config["training"]["num_epochs"],
        batch_size=config["training"]["batch_size"],
        max_length=config["edge"]["max_length"],
        learning_rate=config["training"]["baseline_lr"]
    )
    transfer_time = time.time() - start_time

    api_stats = client.get_stats()

    print(f"\n{'=' * 40}")
    print(f"ICL 实验总结:")
    print(f"  云端 ICL 直接推理准确率: {icl_direct_result['accuracy']:.2f}%")
    print(f"  ICL+全参数微调 准确率: {transfer_result['test_accuracy']:.2f}%")
    print(f"  训练数据: {len(labeled_texts)}条真实 + {transfer_result['pseudo_label_count']}条伪标签")
    print(f"  API 总调用: {api_stats['total_api_calls']} 次")
    print(f"  Token 总消耗: {api_stats['total_tokens']}")
    print(f"{'=' * 40}")

    return {
        "cloud_icl_accuracy": icl_direct_result["accuracy"],
        "edge_icl_accuracy": transfer_result["test_accuracy"],
        "test_accuracy": transfer_result["test_accuracy"],
        "pseudo_label_count": transfer_result["pseudo_label_count"],
        "pseudo_label_accuracy": transfer_result["pseudo_label_accuracy"],
        "labeled_count": len(labeled_texts),
        "total_train_count": transfer_result.get("total_train_count", 0),
        "api_calls": api_stats["total_api_calls"],
        "api_tokens": api_stats["total_tokens"],
        "cloud_inference_time_sec": cloud_inference_time,
        "transfer_time_sec": transfer_time,
        "train_history": transfer_result["train_history"],
        # 保存伪标签数据供实验4复用
        "pseudo_texts": transfer_result.get("pseudo_texts", []),
        "pseudo_labels": transfer_result.get("pseudo_labels", []),
    }


# ============================================================
#  实验4: ICL+LoRA - 云端伪标签 + LoRA微调 (有云端协同 + 参数高效)
# ============================================================
def run_experiment_icl_lora(config, labeled_texts, labeled_labels,
                            pseudo_texts, pseudo_labels,
                            val_texts, val_labels,
                            test_texts, test_labels,
                            device, labeled_size) -> dict:
    """
    实验4: ICL+LoRA (云端协同 + 参数高效微调)
    复用实验3产生的伪标签, 用 LoRA 进行训练 (不重新调 API)
    """
    print("\n" + "#" * 60)
    print("#  实验4: ICL+LoRA - 云端伪标签 + LoRA参数高效微调")
    print(f"#  ({labeled_size} 条真实 + {len(pseudo_texts)} 条伪标签, LoRA微调)")
    print("#" * 60)

    # 合并: 真实标注 + 伪标签
    combined_texts = list(labeled_texts) + list(pseudo_texts)
    combined_labels = list(labeled_labels) + list(pseudo_labels)
    total_train_count = len(combined_texts)

    print(f"\n训练数据:")
    print(f"  真实标注: {labeled_size} 条")
    print(f"  云端伪标签: {len(pseudo_texts)} 条")
    print(f"  合计: {total_train_count} 条")
    print(f"  训练方式: LoRA 参数高效微调")

    # 构建 DataLoader
    _, tokenizer = load_edge_model(config["edge"]["model_name"])
    train_loader, val_loader, test_loader = build_dataloaders(
        tokenizer, combined_texts, combined_labels,
        val_texts, val_labels, test_texts, test_labels,
        max_length=config["edge"]["max_length"],
        batch_size=config["training"]["batch_size"]
    )

    lora_cfg = config["lora"]

    start_time = time.time()
    lora_result = run_lora_finetuning(
        train_loader, val_loader, test_loader,
        edge_model_name=config["edge"]["model_name"],
        device=device,
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        num_epochs=config["training"]["lora_num_epochs"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        log_interval=config["experiment"]["log_interval"]
    )
    train_time = time.time() - start_time

    save_dir = os.path.join(PROJECT_ROOT, config["experiment"]["save_dir"])
    os.makedirs(save_dir, exist_ok=True)
    lora_result["model"].save_pretrained(os.path.join(save_dir, "icl_lora_model"))

    print(f"\n{'=' * 40}")
    print(f"ICL+LoRA 测试准确率: {lora_result['test_accuracy']:.2f}%")
    print(f"训练数据: {labeled_size}条真实 + {len(pseudo_texts)}条伪标签 = {total_train_count}条")
    print(f"可训练参数占比: {lora_result['param_info']['trainable_ratio']:.2f}%")
    print(f"训练耗时: {train_time:.1f}s")
    print(f"{'=' * 40}")

    return {
        "test_accuracy": lora_result["test_accuracy"],
        "test_loss": lora_result["test_loss"],
        "total_params": lora_result["param_info"]["total_params"],
        "trainable_params": lora_result["param_info"]["trainable_params"],
        "trainable_ratio": lora_result["param_info"]["trainable_ratio"],
        "train_time_sec": train_time,
        "train_data_size": total_train_count,
        "labeled_count": labeled_size,
        "pseudo_count": len(pseudo_texts),
        "train_history": lora_result["train_history"],
        "lora_config": {
            "r": lora_cfg["r"],
            "alpha": lora_cfg["lora_alpha"],
            "target_modules": lora_cfg["target_modules"]
        },
    }


# ============================================================
#  打印 2×2 最终对比表
# ============================================================
def print_final_comparison(baseline_r, lora_only_r, icl_r, icl_lora_r, labeled_size):
    """打印 2×2 因子实验最终对比表"""
    print("\n")
    print("=" * 75)
    print("   2×2 因子实验 最终结果对比")
    print("=" * 75)

    print(f"\n实验场景: 端侧仅有 {labeled_size} 条标注数据 (模拟边缘设备标注稀缺)")
    print(f"\n{'─' * 75}")
    print(f"                        │  全参数微调       │  LoRA(仅{lora_only_r['trainable_ratio']:.1f}%参数)")
    print(f"{'─' * 75}")
    print(f"  无云端协同(仅{labeled_size}条标注)│  ① 基线: {baseline_r['test_accuracy']:>6.2f}%  │  ② LoRA: {lora_only_r['test_accuracy']:>6.2f}%")
    print(f"  有云端协同(+伪标签)    │  ③ ICL:  {icl_r['test_accuracy']:>6.2f}%  │  ④ ICL+LoRA: {icl_lora_r['test_accuracy']:>6.2f}%")
    print(f"{'─' * 75}")

    # 云端 ICL 参考
    print(f"\n  参考: 云端 Qwen ICL 直接推理准确率: {icl_r['cloud_icl_accuracy']:.2f}%")

    # 横向对比: 云端协同的效果
    print(f"\n{'─' * 75}")
    print(f"  分析一: 云端协同的增益 (纵向对比)")
    print(f"{'─' * 75}")
    icl_gain_full = icl_r['test_accuracy'] - baseline_r['test_accuracy']
    icl_gain_lora = icl_lora_r['test_accuracy'] - lora_only_r['test_accuracy']
    print(f"  全参数: ICL({icl_r['test_accuracy']:.2f}%) vs 基线({baseline_r['test_accuracy']:.2f}%) → {icl_gain_full:+.2f}%"
          f"  {'✓' if icl_gain_full > 0 else '✗'}")
    print(f"  LoRA:   ICL+LoRA({icl_lora_r['test_accuracy']:.2f}%) vs LoRA({lora_only_r['test_accuracy']:.2f}%) → {icl_gain_lora:+.2f}%"
          f"  {'✓' if icl_gain_lora > 0 else '✗'}")

    # 纵向对比: LoRA参数效率
    print(f"\n{'─' * 75}")
    print(f"  分析二: LoRA 参数效率 (横向对比)")
    print(f"{'─' * 75}")
    lora_vs_bl = lora_only_r['test_accuracy'] - baseline_r['test_accuracy']
    icllora_vs_icl = icl_lora_r['test_accuracy'] - icl_r['test_accuracy']
    print(f"  无云端: LoRA({lora_only_r['test_accuracy']:.2f}%) vs 基线({baseline_r['test_accuracy']:.2f}%) → {lora_vs_bl:+.2f}%"
          f"  (仅{lora_only_r['trainable_ratio']:.2f}%参数)")
    print(f"  有云端: ICL+LoRA({icl_lora_r['test_accuracy']:.2f}%) vs ICL({icl_r['test_accuracy']:.2f}%) → {icllora_vs_icl:+.2f}%"
          f"  (仅{icl_lora_r['trainable_ratio']:.2f}%参数)")

    # 最佳方案
    print(f"\n{'─' * 75}")
    print(f"  核心结论")
    print(f"{'─' * 75}")
    all_methods = {
        "① 基线": baseline_r['test_accuracy'],
        "② LoRA": lora_only_r['test_accuracy'],
        "③ ICL": icl_r['test_accuracy'],
        "④ ICL+LoRA": icl_lora_r['test_accuracy'],
    }
    best_name = max(all_methods, key=all_methods.get)
    best_acc = all_methods[best_name]
    print(f"  最佳端侧方案: {best_name} ({best_acc:.2f}%)")
    print(f"  云端协同平均增益: {(icl_gain_full + icl_gain_lora) / 2:+.2f}%")
    print(f"  LoRA 可训练参数: {lora_only_r['trainable_ratio']:.2f}% ({format_params(lora_only_r['trainable_params'])})")
    if icl_r.get("api_calls"):
        print(f"  API调用: {icl_r['api_calls']}次, Token: {icl_r['api_tokens']}")


def main():
    """主实验流程 - 2×2 因子实验"""
    print("=" * 60)
    print("基于云端协同的端侧小模型能力增强方法研究")
    print("2×2 因子实验: 全参数/LoRA × 无云端/有云端")
    print("任务: 文本情感分析 (SST-2)")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 加载配置
    config = load_config()
    set_seed(config["training"]["seed"])
    device = get_device(config["experiment"]["device"])
    print(f"设备: {device}")

    # ==================== 数据准备 ====================
    print("\n>>> 数据准备")
    data_cfg = config["data"]
    labeled_size = data_cfg["labeled_size"]

    (train_texts, train_labels, val_texts, val_labels,
     test_texts, test_labels, icl_pool) = load_sst2_raw(
        train_size=data_cfg["train_size"],
        val_size=data_cfg["val_size"],
        icl_pool_size=data_cfg["icl_pool_size"],
        seed=config["training"]["seed"]
    )

    # 划分: 前 labeled_size 条作为端侧标注数据, 其余作为"未标注"数据
    labeled_texts = train_texts[:labeled_size]
    labeled_labels = train_labels[:labeled_size]
    unlabeled_texts = train_texts[labeled_size:]
    unlabeled_labels = train_labels[labeled_size:]

    print(f"\n实验场景: 模拟端侧标注数据稀缺")
    print(f"  端侧标注数据: {len(labeled_texts)} 条")
    print(f"  未标注数据 (待云端标注): {len(unlabeled_texts)} 条")
    print(f"  总训练数据: {len(train_texts)} 条")

    # 为端侧模型构建 DataLoader
    _, tokenizer = load_edge_model(config["edge"]["model_name"])

    # 仅少量标注数据的 DataLoader (基线 + LoRA-only 共用)
    labeled_train_loader, val_loader, test_loader = build_dataloaders(
        tokenizer, labeled_texts, labeled_labels,
        val_texts, val_labels, test_texts, test_labels,
        max_length=config["edge"]["max_length"],
        batch_size=config["training"]["batch_size"]
    )

    # ==================== 实验1: 基线 (全参数, 无云端) ====================
    baseline_result = run_experiment_baseline(
        config, labeled_train_loader, val_loader, test_loader,
        device, tokenizer, labeled_size
    )

    # ==================== 实验2: LoRA-only (LoRA, 无云端) ====================
    lora_only_result = run_experiment_lora_only(
        config, labeled_train_loader, val_loader, test_loader,
        device, labeled_size
    )

    # ==================== 实验3: ICL (全参数, 有云端) ====================
    icl_result = run_experiment_icl(
        config, labeled_texts, labeled_labels,
        unlabeled_texts, unlabeled_labels,
        val_texts, val_labels, test_texts, test_labels,
        icl_pool, device
    )

    # ==================== 实验4: ICL+LoRA (LoRA, 有云端) ====================
    # 复用实验3的伪标签, 不重新调 API
    icl_lora_result = run_experiment_icl_lora(
        config, labeled_texts, labeled_labels,
        icl_result["pseudo_texts"], icl_result["pseudo_labels"],
        val_texts, val_labels, test_texts, test_labels,
        device, labeled_size
    )

    # ==================== 综合对比 ====================
    print_final_comparison(baseline_result, lora_only_result, icl_result,
                           icl_lora_result, labeled_size)

    # ==================== 保存所有结果 ====================
    all_results = {
        "experiment_info": {
            "title": "基于云端协同的端侧小模型能力增强方法研究",
            "design": "2×2因子实验: 训练方式(全参数/LoRA) × 云端协同(无/有)",
            "task": "文本情感分析 (SST-2)",
            "cloud_model": config["cloud"]["model_name"],
            "edge_model": config["edge"]["model_name"],
            "labeled_size": labeled_size,
            "total_train_size": data_cfg["train_size"],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(device),
        },
        "baseline": {
            "description": "实验①: 全参数微调, 无云端协同",
            "test_accuracy": baseline_result["test_accuracy"],
            "total_params": baseline_result["total_params"],
            "trainable_params": baseline_result["trainable_params"],
            "trainable_ratio": 100.0,
            "train_data_size": labeled_size,
            "train_time_sec": baseline_result["train_time_sec"],
        },
        "lora_only": {
            "description": "实验②: LoRA微调, 无云端协同",
            "test_accuracy": lora_only_result["test_accuracy"],
            "total_params": lora_only_result["total_params"],
            "trainable_params": lora_only_result["trainable_params"],
            "trainable_ratio": lora_only_result["trainable_ratio"],
            "train_data_size": labeled_size,
            "train_time_sec": lora_only_result["train_time_sec"],
            "lora_config": lora_only_result["lora_config"],
        },
        "icl": {
            "description": "实验③: 全参数微调, 有云端协同(ICL伪标签)",
            "cloud_icl_accuracy": icl_result["cloud_icl_accuracy"],
            "test_accuracy": icl_result["test_accuracy"],
            "pseudo_label_count": icl_result["pseudo_label_count"],
            "pseudo_label_accuracy": icl_result["pseudo_label_accuracy"],
            "labeled_count": icl_result.get("labeled_count", labeled_size),
            "total_train_count": icl_result.get("total_train_count", 0),
            "trainable_ratio": 100.0,
            "api_calls": icl_result.get("api_calls", 0),
            "api_tokens": icl_result.get("api_tokens", 0),
        },
        "icl_lora": {
            "description": "实验④: LoRA微调, 有云端协同(ICL伪标签)",
            "test_accuracy": icl_lora_result["test_accuracy"],
            "total_params": icl_lora_result["total_params"],
            "trainable_params": icl_lora_result["trainable_params"],
            "trainable_ratio": icl_lora_result["trainable_ratio"],
            "train_data_size": icl_lora_result["train_data_size"],
            "labeled_count": labeled_size,
            "pseudo_count": icl_lora_result["pseudo_count"],
            "train_time_sec": icl_lora_result["train_time_sec"],
            "lora_config": icl_lora_result["lora_config"],
        },
    }

    save_results(all_results, "experiment_results.json")

    print("\n实验全部完成！结果已保存到 results/experiment_results.json")
    return all_results


if __name__ == "__main__":
    main()
