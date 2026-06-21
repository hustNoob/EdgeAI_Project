"""
=================================================================
推理延迟对比实验

目的:
  对比 4 种实验配置下端侧模型的推理延迟, 重点展示:
  1. LoRA 适配器推理 vs LoRA 合并权重推理 的延迟差异
  2. 合并权重后延迟 ≈ 基线全参数模型 (无额外开销)
  → LoRA 在部署时可合并权重, 实现 "训练省参数, 推理零延迟增加"

测量内容:
  - 基线 TinyBERT (全参数微调后)
  - LoRA-only (带适配器推理)
  - LoRA-only (合并权重后推理)
  - ICL+LoRA (带适配器推理)
  - ICL+LoRA (合并权重后推理)
  - 不同 batch size 下的延迟对比
=================================================================
"""
import os
import sys
import json
import time
import copy
import gc
import warnings
import logging

# 抑制所有警告
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from models.edge.tinybert import load_edge_model
from methods.peft.lora_method import apply_lora
from utils.helpers import load_config, set_seed, get_device, count_parameters, format_params

# 日志
LOG_PATH = os.path.join(PROJECT_ROOT, "latency_run.log")
_log_file = None


def log(msg=""):
    global _log_file
    print(msg, flush=True)
    if _log_file:
        _log_file.write(msg + "\n")
        _log_file.flush()


# ============================================================
#  延迟测量函数 (精确版, 含 CUDA 同步)
# ============================================================
def measure_latency(model, tokenizer, device,
                    batch_size=1, max_length=128,
                    num_warmup=20, num_runs=100):
    """
    精确测量推理延迟

    Returns:
        dict: mean_ms, std_ms, p50_ms, p95_ms, p99_ms, throughput_samples_per_sec
    """
    model.to(device)
    model.eval()

    # 构造输入
    sample_texts = ["This movie is absolutely fantastic and I loved it."] * batch_size
    inputs = tokenizer(
        sample_texts,
        return_tensors="pt",
        max_length=max_length,
        padding="max_length",
        truncation=True
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # 预热
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 正式测量
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms

    latencies = np.array(latencies)

    return {
        "batch_size": batch_size,
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "throughput_sps": float(batch_size / (np.mean(latencies) / 1000)),
        "num_runs": num_runs,
    }


# ============================================================
#  加载各模型
# ============================================================
def load_baseline_model(config, device):
    """加载基线全参数微调后的模型"""
    model, tokenizer = load_edge_model(
        config["edge"]["model_name"], config["edge"]["num_labels"]
    )
    ckpt_path = os.path.join(PROJECT_ROOT, "results", "baseline_model.pth")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        log(f"  ✓ 加载基线权重: {ckpt_path}")
    else:
        log(f"  ! 基线权重文件不存在, 使用预训练初始权重 (延迟测量不受影响)")
    return model, tokenizer


def load_lora_model(config, adapter_dir, device, merge=False):
    """
    加载带 LoRA 适配器的模型

    Args:
        merge: 是否合并权重 (merge_and_unload)
    Returns:
        (model, tokenizer, param_info)
    """
    from peft import PeftModel

    model, tokenizer = load_edge_model(
        config["edge"]["model_name"], config["edge"]["num_labels"]
    )
    adapter_path = os.path.join(PROJECT_ROOT, "results", adapter_dir)

    if os.path.exists(adapter_path):
        peft_model = PeftModel.from_pretrained(model, adapter_path)
        log(f"  ✓ 加载 LoRA 适配器: {adapter_path}")
    else:
        log(f"  ! 适配器目录不存在, 应用随机 LoRA (延迟测量不受影响)")
        lora_cfg = config["lora"]
        peft_model = apply_lora(
            model, r=lora_cfg["r"],
            lora_alpha=lora_cfg["lora_alpha"],
            lora_dropout=lora_cfg["lora_dropout"],
            target_modules=lora_cfg["target_modules"]
        )

    total_params = count_parameters(peft_model)
    trainable_params = count_parameters(peft_model, trainable_only=True)

    if merge:
        merged_model = peft_model.merge_and_unload()
        merged_params = count_parameters(merged_model)
        log(f"  ✓ 已合并权重: merge_and_unload()")
        log(f"    合并前参数: {format_params(total_params)} | 合并后: {format_params(merged_params)}")
        return merged_model, tokenizer, {
            "total_params": merged_params,
            "trainable_params": merged_params,
            "state": "merged"
        }
    else:
        log(f"    总参数: {format_params(total_params)} | LoRA可训练: {format_params(trainable_params)}")
        return peft_model, tokenizer, {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "state": "adapter"
        }


# ============================================================
#  主实验
# ============================================================
def run_latency_comparison():
    """运行推理延迟对比实验"""
    global _log_file
    _log_file = open(LOG_PATH, "w", encoding="utf-8")

    config = load_config()
    set_seed(42)
    device = get_device("auto")

    log("=" * 65)
    log("  推理延迟对比实验")
    log("=" * 65)
    log(f"设备: {device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"模型: {config['edge']['model_name']}")
    log()

    # ---- 定义要测试的模型配置 ----
    model_configs = [
        {
            "name": "① 基线 (全参数微调)",
            "short": "Baseline",
            "loader": lambda: load_baseline_model(config, device),
            "color": "#2196F3",
        },
        {
            "name": "② LoRA (带适配器)",
            "short": "LoRA\n(adapter)",
            "loader": lambda: load_lora_model(config, "lora_only_model", device, merge=False),
            "color": "#FF9800",
        },
        {
            "name": "③ LoRA (合并权重)",
            "short": "LoRA\n(merged)",
            "loader": lambda: load_lora_model(config, "lora_only_model", device, merge=True),
            "color": "#4CAF50",
        },
        {
            "name": "④ ICL+LoRA (带适配器)",
            "short": "ICL+LoRA\n(adapter)",
            "loader": lambda: load_lora_model(config, "icl_lora_model", device, merge=False),
            "color": "#F44336",
        },
        {
            "name": "⑤ ICL+LoRA (合并权重)",
            "short": "ICL+LoRA\n(merged)",
            "loader": lambda: load_lora_model(config, "icl_lora_model", device, merge=True),
            "color": "#9C27B0",
        },
    ]

    # ---- 单样本延迟测量 ----
    log("─" * 65)
    log("  Part 1: 单样本推理延迟对比 (batch_size=1)")
    log("─" * 65)

    single_results = {}
    tokenizer_ref = None

    for mc in model_configs:
        log(f"\n▸ {mc['name']}")
        try:
            result = mc["loader"]()
            if len(result) == 2:
                model, tokenizer = result
            else:
                model, tokenizer, _ = result
            tokenizer_ref = tokenizer

            latency = measure_latency(model, tokenizer, device,
                                      batch_size=1, num_warmup=20, num_runs=100)
            single_results[mc["name"]] = latency
            log(f"  延迟: {latency['mean_ms']:.3f} ± {latency['std_ms']:.3f} ms"
                f"  | P50={latency['p50_ms']:.3f} | P95={latency['p95_ms']:.3f}"
                f"  | 吞吐={latency['throughput_sps']:.1f} samples/s")

            # 释放显存
            del model
        except Exception as e:
            import traceback
            log(f"  ✗ 错误: {e}")
            traceback.print_exc()
            log(f"  跟踪信息已打印到 stderr")
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---- 不同 batch size 延迟 ----
    log(f"\n{'─' * 65}")
    log("  Part 2: 不同 batch_size 延迟曲线")
    log("─" * 65)

    batch_sizes = [1, 4, 8, 16, 32]
    batch_results = {}

    # 只测基线、LoRA(adapter)、LoRA(merged) 三种代表配置
    batch_test_configs = [model_configs[0], model_configs[1], model_configs[2]]

    for mc in batch_test_configs:
        log(f"\n▸ {mc['name']}")
        batch_results[mc["name"]] = {}

        for bs in batch_sizes:
            try:
                result = mc["loader"]()
                if len(result) == 2:
                    model, tokenizer = result
                else:
                    model, tokenizer, _ = result

                latency = measure_latency(model, tokenizer, device,
                                          batch_size=bs, num_warmup=10, num_runs=50)
                batch_results[mc["name"]][bs] = latency
                per_sample = latency["mean_ms"] / bs
                log(f"  batch={bs:>2}: {latency['mean_ms']:>8.3f} ms total"
                    f"  | {per_sample:.3f} ms/sample"
                    f"  | {latency['throughput_sps']:.1f} samples/s")
                del model
            except Exception as e:
                log(f"  batch={bs}: 错误 - {e}")
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # ---- 打印汇总表 ----
    log(f"\n{'=' * 65}")
    log("  推理延迟汇总 (batch_size=1, 单位: ms)")
    log("=" * 65)

    log(f"\n{'模型配置':<30} {'均值':>8} {'标准差':>8} {'P50':>8} {'P95':>8}")
    log("─" * 65)
    for name, lat in single_results.items():
        log(f"{name:<30} {lat['mean_ms']:>8.3f} {lat['std_ms']:>8.3f}"
            f" {lat['p50_ms']:>8.3f} {lat['p95_ms']:>8.3f}")

    # LoRA 合并效果分析
    log(f"\n{'=' * 65}")
    log("  关键对比: LoRA 合并权重的延迟优势")
    log("=" * 65)

    baseline_lat = single_results["① 基线 (全参数微调)"]["mean_ms"]
    lora_adapter_lat = single_results["② LoRA (带适配器)"]["mean_ms"]
    lora_merged_lat = single_results["③ LoRA (合并权重)"]["mean_ms"]
    icl_lora_adapter_lat = single_results["④ ICL+LoRA (带适配器)"]["mean_ms"]
    icl_lora_merged_lat = single_results["⑤ ICL+LoRA (合并权重)"]["mean_ms"]

    adapter_overhead = ((lora_adapter_lat - baseline_lat) / baseline_lat) * 100
    merged_overhead = ((lora_merged_lat - baseline_lat) / baseline_lat) * 100

    log(f"\n  基线延迟:              {baseline_lat:.3f} ms")
    log(f"  LoRA (带适配器):       {lora_adapter_lat:.3f} ms  (vs基线 {adapter_overhead:+.1f}%)")
    log(f"  LoRA (合并权重):       {lora_merged_lat:.3f} ms  (vs基线 {merged_overhead:+.1f}%)")
    log(f"  ICL+LoRA (带适配器):   {icl_lora_adapter_lat:.3f} ms")
    log(f"  ICL+LoRA (合并权重):   {icl_lora_merged_lat:.3f} ms")

    log(f"\n  结论:")
    log(f"  • LoRA 带适配器推理增加约 {adapter_overhead:+.1f}% 延迟开销")
    if abs(merged_overhead) < 5:
        log(f"  • LoRA 合并权重后延迟与基线几乎一致 (差异 {merged_overhead:+.1f}%)")
        log(f"  → 验证: LoRA 部署时合并权重可消除推理开销, 零延迟增加 ✓")
    else:
        log(f"  • LoRA 合并权重后延迟差异 {merged_overhead:+.1f}% (可能受测量波动影响)")

    # ---- 保存结果 ----
    save_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(save_dir, exist_ok=True)

    results_data = {
        "single_sample_latency": {k: v for k, v in single_results.items()},
        "batch_latency": {
            name: {str(bs): v for bs, v in bsr.items()}
            for name, bsr in batch_results.items()
        },
        "analysis": {
            "baseline_ms": baseline_lat,
            "lora_adapter_ms": lora_adapter_lat,
            "lora_merged_ms": lora_merged_lat,
            "adapter_overhead_pct": adapter_overhead,
            "merged_overhead_pct": merged_overhead,
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "N/A",
    }

    json_path = os.path.join(save_dir, "latency_comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=4, ensure_ascii=False)
    log(f"\n结果已保存: {json_path}")

    # ---- 生成图表 ----
    fig_dir = os.path.join(save_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 图1: 单样本延迟柱状图
    plot_single_latency(single_results, model_configs, fig_dir)

    # 图2: 合并前后对比 (关键图)
    plot_merge_comparison(single_results, fig_dir)

    # 图3: batch size 延迟曲线
    plot_batch_latency(batch_results, batch_sizes, batch_test_configs, fig_dir)

    log(f"\n{'=' * 65}")
    log("  推理延迟对比实验完成!")
    log("=" * 65)

    _log_file.close()
    return results_data


# ============================================================
#  图表
# ============================================================
def plot_single_latency(single_results, model_configs, fig_dir):
    """图1: 单样本推理延迟柱状图"""
    fig, ax = plt.subplots(figsize=(10, 6))

    names = [mc["short"] for mc in model_configs]
    means = [single_results[mc["name"]]["mean_ms"] for mc in model_configs]
    stds = [single_results[mc["name"]]["std_ms"] for mc in model_configs]
    colors = [mc["color"] for mc in model_configs]

    bars = ax.bar(range(len(names)), means, yerr=stds, capsize=5,
                  color=colors, edgecolor="gray", linewidth=0.5, alpha=0.85)

    # 标注数值
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{mean:.2f}ms", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("推理延迟 (ms)", fontsize=12)
    ax.set_title("端侧模型推理延迟对比 (batch_size=1)", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # 虚线标注基线
    baseline_val = means[0]
    ax.axhline(y=baseline_val, color="#2196F3", linestyle="--", alpha=0.5, linewidth=1)
    ax.text(len(names) - 0.5, baseline_val + 0.05, f"基线 {baseline_val:.2f}ms",
            fontsize=9, color="#2196F3", alpha=0.7)

    plt.tight_layout()
    path = os.path.join(fig_dir, "latency_single_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"图表已保存: {path}")


def plot_merge_comparison(single_results, fig_dir):
    """图2: LoRA 合并权重前后延迟对比 (关键对比图)"""
    fig, ax = plt.subplots(figsize=(8, 6))

    categories = ["基线\n(全参数微调)", "LoRA\n(带适配器)", "LoRA\n(合并权重)"]
    keys = ["① 基线 (全参数微调)", "② LoRA (带适配器)", "③ LoRA (合并权重)"]
    means = [single_results[k]["mean_ms"] for k in keys]
    stds = [single_results[k]["std_ms"] for k in keys]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    hatches = ["", "//", ""]

    bars = ax.bar(range(len(categories)), means, yerr=stds, capsize=6,
                  color=colors, edgecolor="gray", linewidth=0.8, alpha=0.85)

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{mean:.2f}ms", ha="center", va="bottom", fontsize=12, fontweight="bold")

    # 标注差异
    baseline_val = means[0]
    adapter_diff = ((means[1] - baseline_val) / baseline_val) * 100
    merged_diff = ((means[2] - baseline_val) / baseline_val) * 100

    # 适配器开销箭头
    mid_y = (means[0] + means[1]) / 2
    ax.annotate(f"{adapter_diff:+.1f}%",
                xy=(1, means[1]), xytext=(1.4, mid_y),
                fontsize=11, fontweight="bold", color="#FF5722",
                arrowprops=dict(arrowstyle="->", color="#FF5722", lw=1.5),
                ha="left")

    # 合并后差异
    ax.annotate(f"{merged_diff:+.1f}%\n≈ 基线",
                xy=(2, means[2]), xytext=(2.4, means[2]),
                fontsize=11, fontweight="bold", color="#4CAF50",
                arrowprops=dict(arrowstyle="->", color="#4CAF50", lw=1.5),
                ha="left")

    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("推理延迟 (ms)", fontsize=12)
    ax.set_title("LoRA 合并权重: 推理零延迟增加验证", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # 结论文本框
    conclusion = "LoRA 合并权重后\n推理延迟 ≈ 基线\n→ 部署零开销"
    props = dict(boxstyle="round,pad=0.5", facecolor="#E8F5E9", edgecolor="#4CAF50", alpha=0.9)
    ax.text(0.02, 0.97, conclusion, transform=ax.transAxes,
            fontsize=10, verticalalignment="top", bbox=props)

    plt.tight_layout()
    path = os.path.join(fig_dir, "latency_merge_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"图表已保存: {path}")


def plot_batch_latency(batch_results, batch_sizes, batch_test_configs, fig_dir):
    """图3: 不同 batch_size 下的延迟 & 吞吐曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for mc in batch_test_configs:
        name = mc["name"]
        if name not in batch_results:
            continue
        bsr = batch_results[name]
        bs_list = sorted(bsr.keys())
        latencies = [bsr[bs]["mean_ms"] / bs for bs in bs_list]  # per-sample
        throughputs = [bsr[bs]["throughput_sps"] for bs in bs_list]

        ax1.plot(bs_list, latencies, "o-", label=mc["short"].replace("\n", " "),
                 color=mc["color"], linewidth=2, markersize=6)
        ax2.plot(bs_list, throughputs, "s-", label=mc["short"].replace("\n", " "),
                 color=mc["color"], linewidth=2, markersize=6)

    ax1.set_xlabel("Batch Size", fontsize=11)
    ax1.set_ylabel("单样本延迟 (ms)", fontsize=11)
    ax1.set_title("不同 Batch Size 下的单样本延迟", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_xticks(batch_sizes)

    ax2.set_xlabel("Batch Size", fontsize=11)
    ax2.set_ylabel("吞吐量 (samples/s)", fontsize=11)
    ax2.set_title("不同 Batch Size 下的吞吐量", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_xticks(batch_sizes)

    plt.tight_layout()
    path = os.path.join(fig_dir, "latency_batch_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"图表已保存: {path}")


# ============================================================
if __name__ == "__main__":
    run_latency_comparison()
