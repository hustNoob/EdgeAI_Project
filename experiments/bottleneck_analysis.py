"""
=================================================================
端侧部署瓶颈分析脚本

课题要求: "分析轻量级模型在端侧部署中的瓶颈"
分析内容:
  1. TinyBERT 端侧模型画像 (参数量、推理延迟、内存占用)
  2. 云端大模型 vs 端侧小模型 概念性对比
  3. 端侧标注数据稀缺导致性能受限分析
  4. 生成分析图表
=================================================================
"""
import os
import sys
import json
import time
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from models.edge.tinybert import load_edge_model, evaluate
from utils.helpers import load_config, set_seed, get_device, count_parameters
from utils.data_loader import load_sst2_raw, build_dataloaders

# 日志文件
LOG_PATH = os.path.join(PROJECT_ROOT, "bottleneck_run.log")
_log_file = None


def log(msg=""):
    global _log_file
    print(msg, flush=True)
    if _log_file:
        _log_file.write(msg + "\n")
        _log_file.flush()


def measure_model_profile(model, tokenizer, device, num_warmup=10, num_runs=100):
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    sample_text = "This movie is absolutely fantastic and I enjoyed every minute of it."
    inputs = tokenizer(sample_text, return_tensors="pt", max_length=128,
                       padding="max_length", truncation=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    gpu_mem_mb = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        torch.cuda.synchronize()
        gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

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
            latencies.append((t1 - t0) * 1000)
    latencies = np.array(latencies)

    batch_ids = input_ids.repeat(32, 1)
    batch_mask = attention_mask.repeat(32, 1)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids=batch_ids, attention_mask=batch_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    batch_latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(input_ids=batch_ids, attention_mask=batch_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            batch_latencies.append((t1 - t0) * 1000)
    batch_latencies = np.array(batch_latencies)

    return {
        "total_params": total_params,
        "total_params_m": total_params / 1e6,
        "model_size_mb": model_size_mb,
        "gpu_memory_mb": gpu_mem_mb,
        "inference_latency_ms": {
            "mean": float(np.mean(latencies)),
            "std": float(np.std(latencies)),
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
            "min": float(np.min(latencies)),
            "max": float(np.max(latencies)),
        },
        "batch32_latency_ms": {
            "mean": float(np.mean(batch_latencies)),
            "std": float(np.std(batch_latencies)),
            "per_sample": float(np.mean(batch_latencies) / 32),
        },
    }


def measure_data_scarcity(config, device):
    from models.edge.tinybert import train_baseline

    set_seed(config["training"]["seed"])
    log("  加载数据集...")

    (train_texts, train_labels, val_texts, val_labels,
     test_texts, test_labels, _) = load_sst2_raw(
        train_size=2000, val_size=400, icl_pool_size=0,
        seed=config["training"]["seed"]
    )
    log(f"  数据加载完成: train={len(train_texts)}, val={len(val_texts)}, test={len(test_texts)}")

    _, tokenizer = load_edge_model(config["edge"]["model_name"])

    data_sizes = [50, 100, 200, 500, 1000, 2000]
    results = []

    for size in data_sizes:
        log(f"\n  训练数据量: {size} 条...")
        set_seed(config["training"]["seed"])

        train_loader, val_loader, test_loader = build_dataloaders(
            tokenizer, train_texts[:size], train_labels[:size],
            val_texts, val_labels, test_texts, test_labels,
            max_length=config["edge"]["max_length"],
            batch_size=config["training"]["batch_size"]
        )

        model, _ = load_edge_model(config["edge"]["model_name"], num_labels=2)
        history = train_baseline(
            model, train_loader, val_loader, device,
            num_epochs=config["training"]["num_epochs"],
            learning_rate=config["training"]["baseline_lr"],
            weight_decay=config["training"]["weight_decay"],
            warmup_ratio=config["training"]["warmup_ratio"],
            log_interval=999
        )

        test_result = evaluate(model, test_loader, device)
        acc = test_result["accuracy"]
        results.append({
            "data_size": size,
            "test_accuracy": acc,
            "best_val_accuracy": history["best_acc"],
        })
        log(f"    -> 测试准确率: {acc:.2f}%")

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def print_report(profile, scarcity_results, experiment_results):
    log()
    log("=" * 70)
    log("  端侧部署瓶颈分析报告")
    log("=" * 70)

    log("\n--- 1. 端侧模型画像: TinyBERT-4L-312D ---")
    log(f"  模型架构:         BERT-4Layer, Hidden=312, Heads=12")
    log(f"  总参数量:         {profile['total_params']:,} ({profile['total_params_m']:.2f}M)")
    log(f"  模型体积:         {profile['model_size_mb']:.1f} MB")
    log(f"  GPU显存占用:      {profile['gpu_memory_mb']:.1f} MB")
    lat = profile["inference_latency_ms"]
    log(f"  单条推理延迟:     {lat['mean']:.2f} +/- {lat['std']:.2f} ms (P50={lat['p50']:.2f}, P95={lat['p95']:.2f})")
    bat = profile["batch32_latency_ms"]
    log(f"  批量推理(batch=32): {bat['mean']:.1f} ms (每条 {bat['per_sample']:.2f} ms)")

    log("\n--- 2. 云端大模型 vs 端侧小模型 ---")
    log(f"  {'指标':<16}  {'云端 Qwen-7B':<20}  {'端侧 TinyBERT':<20}")
    log(f"  {'-'*58}")
    log(f"  {'参数量':<16}  {'~7,000M (7B)':<20}  {profile['total_params_m']:.2f}M")
    log(f"  {'模型层数':<14}  {'32层 Transformer':<20}  {'4层 Transformer'}")
    log(f"  {'隐藏维度':<14}  {'3,584':<20}  {'312'}")
    log(f"  {'部署方式':<14}  {'云端API':<20}  {'端侧本地部署'}")
    log(f"  {'计算需求':<14}  {'>=16GB GPU':<20}  {'<1GB GPU'}")
    log(f"  {'推理延迟':<14}  {'~500-2000ms*':<20}  {lat['mean']:.1f}ms")
    log(f"  {'隐私性':<16}  {'数据需上传云端':<20}  {'数据留在本地'}")
    log(f"  {'离线可用':<14}  {'需网络连接':<20}  {'完全离线'}")
    cloud_acc = experiment_results.get("icl", {}).get("cloud_icl_accuracy", 96.48)
    baseline_acc = experiment_results.get("baseline", {}).get("test_accuracy", 79.36)
    log(f"  {'SST-2准确率':<12}  {cloud_acc:.1f}% (ICL推理)      {baseline_acc:.1f}% (200条微调)")
    log(f"\n  * 云端延迟受网络影响大, 仅为概念性参考")
    log(f"  端侧优势: 低延迟、隐私保护、离线可用")
    log(f"  端侧瓶颈: 参数量仅为云端的 {profile['total_params_m']/7000*100:.2f}%, 性能受限")

    log("\n--- 3. 端侧标注数据稀缺 -> 性能受限 ---")
    full_acc = None
    for r in scarcity_results:
        if r["data_size"] == 2000:
            full_acc = r["test_accuracy"]
    log(f"  标注数据量    测试准确率     vs 2000条")
    for r in scarcity_results:
        diff = f"  ({r['test_accuracy'] - full_acc:+.1f}%)" if full_acc and r["data_size"] != 2000 else "  (基准)"
        log(f"  {r['data_size']:>6} 条     {r['test_accuracy']:>6.2f}%    {diff}")
    log(f"\n  仅 200 条标注时, 性能显著低于 2000 条全量训练")
    log(f"  端侧标注成本高、数据获取困难, 是关键瓶颈")
    log(f"  解决方案: 借助云端 ICL 生成伪标签, 缓解数据稀缺")

    log("\n--- 4. 端侧部署瓶颈总结 ---")
    log(f"  瓶颈一: 模型容量受限")
    log(f"    TinyBERT {profile['total_params_m']:.1f}M 参数, 仅为 Qwen-7B 的 {profile['total_params_m']/7000*100:.2f}%")
    log(f"  瓶颈二: 标注数据稀缺")
    if full_acc:
        acc_200 = next(r["test_accuracy"] for r in scarcity_results if r["data_size"] == 200)
        log(f"    200条 vs 2000条 差距约 {full_acc - acc_200:.1f}%")
    log(f"  瓶颈三: 计算资源受限")
    log(f"    端侧GPU显存仅4GB, 无法部署大模型")
    log(f"    LoRA 仅训练 0.56% 参数也是对此的应对")
    log(f"\n  本研究的解决思路:")
    log(f"    云端协同 (ICL伪标签) -> 缓解瓶颈二")
    log(f"    参数高效微调 (LoRA)  -> 应对瓶颈一和三")


def plot_figures(profile, scarcity_results, experiment_results):
    figures_dir = os.path.join(PROJECT_ROOT, "results", "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # 图1: 数据稀缺性曲线
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sizes = [r["data_size"] for r in scarcity_results]
    accs = [r["test_accuracy"] for r in scarcity_results]

    ax.plot(sizes, accs, 'o-', color='#3498db', linewidth=2.5, markersize=8,
            label='TinyBERT 全参数微调', zorder=5)
    for s, a in zip(sizes, accs):
        offset_y = 1.5 if s != 100 else -3
        ax.annotate(f'{a:.1f}%', (s, a), textcoords="offset points",
                    xytext=(0, offset_y), ha='center', fontsize=10, fontweight='bold')

    idx_200 = sizes.index(200)
    ax.axvline(x=200, color='#e74c3c', linestyle='--', alpha=0.6, linewidth=1.5)
    ax.annotate('端侧标注\n(200条)', xy=(200, accs[idx_200]),
                xytext=(350, accs[idx_200] - 6),
                fontsize=10, color='#e74c3c',
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))

    icl_acc = experiment_results.get("icl", {}).get("test_accuracy", 83.37)
    ax.axhline(y=icl_acc, color='#2ecc71', linestyle='--', alpha=0.6, linewidth=1.5)
    ax.text(1800, icl_acc + 0.8, f'ICL增强: {icl_acc:.1f}%', color='#2ecc71',
            fontsize=10, ha='right', style='italic')
    ax.fill_between([150, 250], accs[idx_200], icl_acc, alpha=0.1, color='#2ecc71')
    ax.annotate(f'云端协同\n增益 +{icl_acc - accs[idx_200]:.1f}%',
                xy=(200, (accs[idx_200] + icl_acc) / 2),
                xytext=(550, (accs[idx_200] + icl_acc) / 2 - 2),
                fontsize=10, color='#27ae60', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.5))

    ax.set_xlabel("端侧标注数据量 (条)", fontsize=13)
    ax.set_ylabel("测试准确率 (%)", fontsize=13)
    ax.set_title("端侧瓶颈: 标注数据稀缺对模型性能的影响", fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_ylim(min(accs) - 5, max(max(accs), icl_acc) + 5)
    ax.legend(fontsize=11, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path1 = os.path.join(figures_dir, "data_scarcity_curve.png")
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    log(f"  图表已保存: {path1}")
    plt.close()

    # 图2: 云端 vs 端侧
    fig = plt.figure(figsize=(13, 5.5))
    ax1 = fig.add_subplot(121)
    models = ["TinyBERT-4L\n(端侧)", "Qwen2-7B\n(云端)"]
    params = [profile['total_params_m'], 7000]
    colors = ['#3498db', '#e74c3c']
    bars = ax1.bar(models, params, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
    ax1.set_yscale('log')
    ax1.set_ylabel("参数量 (M, 对数刻度)", fontsize=12)
    ax1.set_title("模型参数量对比", fontsize=14, fontweight='bold')
    for bar, p in zip(bars, params):
        label_text = f"{p:.1f}M" if p < 100 else f"{p/1000:.0f}B"
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height()*1.2,
                 label_text, ha='center', va='bottom', fontsize=14, fontweight='bold')
    ax1.text(0.5, 0.45, f'差距: {7000/profile["total_params_m"]:.0f}x',
             transform=ax1.transAxes, ha='center', fontsize=16,
             color='#e74c3c', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffeaa7', alpha=0.8))
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    ax2 = fig.add_subplot(122, polar=True)
    categories = ['参数规模', '推理速度', '隐私保护', '离线能力', '部署成本', '任务性能']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    edge_values = [2, 9, 10, 10, 9, 6] + [2]
    cloud_values = [10, 4, 3, 1, 3, 9] + [10]
    ax2.set_theta_offset(np.pi / 2)
    ax2.set_theta_direction(-1)
    ax2.plot(angles, edge_values, 'o-', linewidth=2, color='#3498db', label='端侧 TinyBERT')
    ax2.fill(angles, edge_values, alpha=0.15, color='#3498db')
    ax2.plot(angles, cloud_values, 's-', linewidth=2, color='#e74c3c', label='云端 Qwen-7B')
    ax2.fill(angles, cloud_values, alpha=0.15, color='#e74c3c')
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=10)
    ax2.set_ylim(0, 11)
    ax2.set_yticks([2, 4, 6, 8, 10])
    ax2.set_yticklabels(['2', '4', '6', '8', '10'], fontsize=8)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax2.set_title("云端 vs 端侧 多维对比", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    path2 = os.path.join(figures_dir, "cloud_vs_edge_comparison.png")
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    log(f"  图表已保存: {path2}")
    plt.close()

    # 图3: 推理性能画像
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    lat = profile["inference_latency_ms"]
    metrics = ['均值', 'P50', 'P95', 'P99']
    values = [lat['mean'], lat['p50'], lat['p95'], lat['p99']]
    colors = ['#3498db', '#2ecc71', '#e67e22', '#e74c3c']
    bars = ax1.bar(metrics, values, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
    for bar, v in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                 f'{v:.2f}ms', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax1.set_ylabel("延迟 (ms)", fontsize=12)
    ax1.set_title("TinyBERT 单条推理延迟", fontsize=13, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(axis='y', alpha=0.3)

    resource_labels = ['模型体积\n(MB)', 'GPU显存\n(MB)', 'LoRA可训练\n参数 (KB)']
    resource_values = [profile['model_size_mb'], profile['gpu_memory_mb'], 80498 * 4 / 1024]
    resource_colors = ['#9b59b6', '#e67e22', '#2ecc71']
    bars = ax2.bar(resource_labels, resource_values, color=resource_colors, width=0.5, edgecolor='white', linewidth=1.5)
    for bar, v in zip(bars, resource_values):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax2.set_ylabel("大小", fontsize=12)
    ax2.set_title("TinyBERT 资源占用", fontsize=13, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(axis='y', alpha=0.3)
    plt.suptitle("端侧模型推理性能画像", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    path3 = os.path.join(figures_dir, "edge_inference_profile.png")
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    log(f"  图表已保存: {path3}")
    plt.close()


def main():
    global _log_file
    _log_file = open(LOG_PATH, "w", encoding="utf-8")

    log("=" * 60)
    log("端侧部署瓶颈分析")
    log("=" * 60)

    config = load_config()
    set_seed(config["training"]["seed"])
    device = get_device(config["experiment"]["device"])
    log(f"设备: {device}")

    results_path = os.path.join(PROJECT_ROOT, "results", "experiment_results.json")
    with open(results_path, "r", encoding="utf-8") as f:
        experiment_results = json.load(f)

    # 1. 模型推理画像
    log("\n>>> 1. 测量 TinyBERT 推理性能画像")
    model, tokenizer = load_edge_model(config["edge"]["model_name"], num_labels=2)
    profile = measure_model_profile(model, tokenizer, device)
    log(f"  参数量: {profile['total_params']:,} ({profile['total_params_m']:.2f}M)")
    log(f"  模型体积: {profile['model_size_mb']:.1f} MB")
    log(f"  GPU显存: {profile['gpu_memory_mb']:.1f} MB")
    log(f"  推理延迟: {profile['inference_latency_ms']['mean']:.2f} ms")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. 数据稀缺性分析
    log("\n>>> 2. 测量标注数据稀缺对性能的影响")
    log("  (依次用 50/100/200/500/1000/2000 条数据训练)")
    scarcity_results = measure_data_scarcity(config, device)

    # 3. 报告
    print_report(profile, scarcity_results, experiment_results)

    # 4. 图表
    log("\n>>> 生成瓶颈分析图表")
    plot_figures(profile, scarcity_results, experiment_results)

    # 5. 保存
    analysis_data = {
        "model_profile": profile,
        "data_scarcity": scarcity_results,
        "cloud_vs_edge": {
            "edge_model": "TinyBERT-4L-312D",
            "edge_params_m": profile["total_params_m"],
            "cloud_model": "Qwen2-7B-Instruct",
            "cloud_params_m": 7000,
            "param_ratio": profile["total_params_m"] / 7000 * 100,
            "edge_inference_ms": profile["inference_latency_ms"]["mean"],
            "edge_gpu_mb": profile["gpu_memory_mb"],
        },
    }
    save_path = os.path.join(PROJECT_ROOT, "results", "bottleneck_analysis.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(analysis_data, f, ensure_ascii=False, indent=4)
    log(f"\n分析数据已保存: {save_path}")
    log("\n瓶颈分析完成!")
    _log_file.close()


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception as e:
        err_msg = f"\nERROR: {e}\n{traceback.format_exc()}"
        print(err_msg, flush=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(err_msg)
        sys.exit(1)
