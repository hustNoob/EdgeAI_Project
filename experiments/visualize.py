"""
实验结果可视化脚本 (2×2 因子实验)
生成论文所需的对比图表
"""
import os
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_results(filename: str = "experiment_results.json"):
    """加载实验结果"""
    path = os.path.join(PROJECT_ROOT, "results", filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_accuracy_comparison(results: dict, save_path: str = None):
    """图1: 2×2 因子实验准确率对比柱状图"""
    fig, ax = plt.subplots(figsize=(10, 6))

    labeled_size = results.get("experiment_info", {}).get("labeled_size", 200)

    methods = [
        f"① 基线\n(全参数,{labeled_size}条)",
        f"② LoRA\n(仅LoRA,{labeled_size}条)",
        "③ ICL\n(全参数+伪标签)",
        "④ ICL+LoRA\n(LoRA+伪标签)"
    ]
    accs = [
        results["baseline"]["test_accuracy"],
        results["lora_only"]["test_accuracy"],
        results["icl"]["test_accuracy"],
        results["icl_lora"]["test_accuracy"],
    ]
    colors = ["#95a5a6", "#e67e22", "#3498db", "#2ecc71"]

    bars = ax.bar(methods, accs, color=colors, width=0.6, edgecolor="white", linewidth=1.5)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

    # 添加云端ICL参考线
    cloud_acc = results["icl"]["cloud_icl_accuracy"]
    ax.axhline(y=cloud_acc, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.text(3.5, cloud_acc + 0.5, f'云端Qwen ICL: {cloud_acc:.1f}%',
            ha='right', va='bottom', fontsize=10, color='#e74c3c', style='italic')

    # 分组标注
    ax.annotate('', xy=(0, -8), xytext=(1, -8),
                xycoords=('data', 'axes fraction'),
                textcoords=('data', 'axes fraction'),
                arrowprops=dict(arrowstyle='-', color='gray', lw=1.5))
    ax.text(0.5, -0.12, '无云端协同', ha='center', va='top',
            transform=ax.get_xaxis_transform(), fontsize=10, color='gray')
    ax.text(2.5, -0.12, '有云端协同', ha='center', va='top',
            transform=ax.get_xaxis_transform(), fontsize=10, color='#3498db')

    ax.set_ylabel("准确率 (%)", fontsize=13)
    ax.set_title("2×2 因子实验: 端侧模型准确率对比 (SST-2)", fontsize=15, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PROJECT_ROOT, "results", "figures", "accuracy_comparison.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {save_path}")
    plt.close()


def plot_2x2_heatmap(results: dict, save_path: str = None):
    """图2: 2×2 因子实验效果热力图"""
    fig, ax = plt.subplots(figsize=(8, 6))

    # 2×2 矩阵
    data = np.array([
        [results["baseline"]["test_accuracy"], results["lora_only"]["test_accuracy"]],
        [results["icl"]["test_accuracy"], results["icl_lora"]["test_accuracy"]]
    ])

    im = ax.imshow(data, cmap='YlGn', aspect='auto', vmin=60, vmax=95)

    # 标签
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["全参数微调\n(100%参数)", f"LoRA微调\n({results['lora_only']['trainable_ratio']:.1f}%参数)"],
                       fontsize=12)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["无云端协同\n(仅端侧标注)", "有云端协同\n(+ICL伪标签)"], fontsize=12)

    # 在每个格子中显示数值
    labels = [["① 基线", "② LoRA"], ["③ ICL", "④ ICL+LoRA"]]
    for i in range(2):
        for j in range(2):
            text_color = "white" if data[i, j] > 85 else "black"
            ax.text(j, i, f"{labels[i][j]}\n{data[i, j]:.2f}%",
                    ha="center", va="center", fontsize=14, fontweight='bold',
                    color=text_color)

    # 添加增益箭头标注
    baseline = data[0, 0]
    for i in range(2):
        for j in range(2):
            if i == 0 and j == 0:
                continue
            gain = data[i, j] - baseline
            ax.text(j, i + 0.35, f"(vs基线: {gain:+.2f}%)",
                    ha="center", va="center", fontsize=9,
                    color="darkgreen" if gain > 0 else "red")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("准确率 (%)", fontsize=11)

    ax.set_title("2×2 因子实验效果矩阵", fontsize=15, fontweight='bold')
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PROJECT_ROOT, "results", "figures", "factor_heatmap.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {save_path}")
    plt.close()


def plot_gain_analysis(results: dict, save_path: str = None):
    """图3: 云端协同增益 + LoRA效率分析"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    baseline_acc = results["baseline"]["test_accuracy"]
    lora_only_acc = results["lora_only"]["test_accuracy"]
    icl_acc = results["icl"]["test_accuracy"]
    icl_lora_acc = results["icl_lora"]["test_accuracy"]

    # --- 左图: 云端协同增益 (纵向) ---
    categories = ["全参数微调", "LoRA微调"]
    without_cloud = [baseline_acc, lora_only_acc]
    with_cloud = [icl_acc, icl_lora_acc]
    gains = [icl_acc - baseline_acc, icl_lora_acc - lora_only_acc]

    x = np.arange(len(categories))
    width = 0.3

    bars1 = ax1.bar(x - width/2, without_cloud, width, label='无云端协同',
                     color='#95a5a6', edgecolor='white', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, with_cloud, width, label='有云端协同(ICL)',
                     color='#3498db', edgecolor='white', linewidth=1.5)

    for bar, acc in zip(list(bars1) + list(bars2), without_cloud + with_cloud):
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.3,
                 f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 增益箭头
    for i, gain in enumerate(gains):
        ax1.annotate(f'+{gain:.1f}%', xy=(x[i] + width/2, with_cloud[i]),
                     xytext=(x[i] + width + 0.15, with_cloud[i] - 2),
                     fontsize=11, color='#27ae60', fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.5))

    ax1.set_ylabel("准确率 (%)", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=12)
    ax1.set_title("云端协同的增益效果", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.set_ylim(0, max(with_cloud) + 8)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(axis='y', alpha=0.3)

    # --- 右图: 参数效率对比 (横向) ---
    bl_params = results["baseline"]["trainable_params"]
    lr_params = results["lora_only"]["trainable_params"]

    methods = ["④ ICL+LoRA", "③ ICL\n(全参数)", "② LoRA", "① 基线\n(全参数)"]
    accs = [icl_lora_acc, icl_acc, lora_only_acc, baseline_acc]
    params = [lr_params / 1e6, bl_params / 1e6, lr_params / 1e6, bl_params / 1e6]
    colors = ["#2ecc71", "#3498db", "#e67e22", "#95a5a6"]

    bars = ax2.barh(methods, accs, color=colors, height=0.5, edgecolor='white', linewidth=1.5)
    for bar, acc, param in zip(bars, accs, params):
        label = f'{acc:.1f}% ({param:.3f}M)' if param < 1 else f'{acc:.1f}% ({param:.1f}M)'
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2.,
                 label, ha='left', va='center', fontsize=11)

    ax2.set_xlabel("准确率 (%)", fontsize=12)
    ax2.set_xlim(0, max(accs) + 15)
    ax2.set_title("准确率 vs 可训练参数量", fontsize=14, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(axis='x', alpha=0.3)

    plt.suptitle("云端协同的端侧小模型能力增强 - 综合分析",
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PROJECT_ROOT, "results", "figures", "gain_analysis.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {save_path}")
    plt.close()


def plot_cloud_edge_pipeline(results: dict, save_path: str = None):
    """图4: 云端伪标签质量分析"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 子图1: 伪标签质量饼图
    pseudo_acc = results["icl"]["pseudo_label_accuracy"]
    ax1.pie([pseudo_acc, 100 - pseudo_acc],
            labels=[f"与真实一致\n{pseudo_acc:.1f}%", f"不一致\n{100 - pseudo_acc:.1f}%"],
            colors=["#2ecc71", "#e74c3c"], autopct='', startangle=90,
            textprops={'fontsize': 12}, explode=[0.03, 0.03])
    ax1.set_title("云端 Qwen ICL 伪标签质量", fontsize=13, fontweight='bold')

    # 子图2: 数据组成对比
    labeled_size = results.get("experiment_info", {}).get("labeled_size", 200)
    pseudo_count = results["icl"]["pseudo_label_count"]

    categories = ["① 基线 / ② LoRA", "③ ICL / ④ ICL+LoRA"]
    real_data = [labeled_size, labeled_size]
    pseudo_data = [0, pseudo_count]

    x = np.arange(len(categories))
    width = 0.4

    ax2.bar(x, real_data, width, label=f'真实标注 ({labeled_size}条)',
            color='#3498db', edgecolor='white')
    ax2.bar(x, pseudo_data, width, bottom=real_data,
            label=f'云端伪标签 ({pseudo_count}条)',
            color='#e67e22', edgecolor='white')

    for i, (r, p) in enumerate(zip(real_data, pseudo_data)):
        total = r + p
        ax2.text(i, total + 20, f'{total}条', ha='center', fontsize=12, fontweight='bold')

    ax2.set_ylabel("训练数据量 (条)", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=11)
    ax2.set_title("训练数据组成对比", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PROJECT_ROOT, "results", "figures", "cloud_edge_analysis.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {save_path}")
    plt.close()


def generate_all_figures():
    """生成所有可视化图表"""
    print("=" * 50)
    print("生成 2×2 因子实验可视化图表")
    print("=" * 50)

    results = load_results()

    plot_accuracy_comparison(results)
    plot_2x2_heatmap(results)
    plot_gain_analysis(results)
    plot_cloud_edge_pipeline(results)

    print("\n所有图表已生成完成！保存在 results/figures/ 目录下")


if __name__ == "__main__":
    generate_all_figures()
