# 基于云端协同的端侧小模型能力增强方法研究

Research on Methods for Enhancing the Capabilities of Edge-Side Small Models Based on Cloud Collaboration

## 做了什么

以文本情感分析（SST-2）为任务，探索轻量级端侧模型的性能瓶颈，并设计两种基于云端大模型的能力增强策略：

- **ICL（上下文学习）**：云端 Qwen2-7B 通过 few-shot 推理为端侧生成伪标签，迁移知识
- **LoRA（参数高效微调）**：在 TinyBERT 上插入低秩适配矩阵，仅训练极少参数

实验对比了 2x2 因子设计（全参数微调 / LoRA × 无云端协同 / 有云端协同），验证云端协同的有效性。

## 技术栈

| 组件 | 选型 |
|------|------|
| 云端大模型 | Qwen2-7B-Instruct（阿里云百炼 DashScope API） |
| 端侧小模型 | TinyBERT-4L-312D（HuggingFace, ~14M 参数） |
| 数据集 | SST-2（自动从 HuggingFace 下载） |
| 框架 | PyTorch + Transformers + PEFT |

## 快速复现

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置阿里云百炼 API Key（需自行申请）
#    Windows PowerShell:
$env:DASHSCOPE_API_KEY="你的API Key"
#    Linux / macOS:
export DASHSCOPE_API_KEY="你的API Key"

# 3. 运行全部实验（2x2 因子设计，4 组对比）
python experiments/run_all.py

# 4. 生成可视化图表
python experiments/visualize.py
```

## 项目结构

```
EdgeAI_Project/
├── configs/              # 实验配置（API Key 通过环境变量注入）
├── models/               # 云端 Qwen 客户端 & 端侧 TinyBERT
├── methods/              # ICL & LoRA 方法实现
├── experiments/          # 实验脚本
├── utils/                # 数据加载 & 工具函数
├── data/                 # 数据集
└── results/              # 实验结果、LoRA 权重、图表
```
