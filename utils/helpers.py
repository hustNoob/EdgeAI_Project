"""
通用工具函数
"""
import os
import re
import random
import json
import time
from typing import Dict, Any

import yaml
import torch
import numpy as np


def _resolve_env_vars(obj):
    """递归展开配置中的 ${ENV_VAR} 环境变量引用"""
    if isinstance(obj, str):
        pattern = re.compile(r'\$\{(\w+)\}')
        matches = pattern.findall(obj)
        for var in matches:
            env_val = os.environ.get(var, "")
            obj = obj.replace(f"${{{var}}}", env_val)
        return obj
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    return obj


def load_config(config_path: str = None) -> Dict[str, Any]:
    """加载 YAML 配置文件，自动展开 ${ENV_VAR} 环境变量"""
    if config_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, "configs", "config.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return _resolve_env_vars(config)


def set_seed(seed: int = 42):
    """设置全局随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_device(preference: str = "auto") -> torch.device:
    """获取计算设备"""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def count_parameters(model, trainable_only: bool = False) -> int:
    """统计模型参数量"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_params(num: int) -> str:
    """格式化参数量显示"""
    if num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.1f}K"
    return str(num)


def save_results(results: Dict, filename: str, save_dir: str = "results"):
    """保存实验结果到JSON"""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_path = os.path.join(project_root, save_dir, filename)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"结果已保存至: {save_path}")


def measure_inference_time(model, tokenizer, texts: list,
                           device: torch.device, num_runs: int = 3) -> float:
    """
    测量端侧模型推理平均延迟 (ms/sample)
    """
    model.eval()
    model.to(device)

    encodings = tokenizer(
        texts[:min(32, len(texts))],
        truncation=True, padding="max_length",
        max_length=128, return_tensors="pt"
    ).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(3):
            _ = model(**encodings)

    # 正式测量
    total_time = 0.0
    n_samples = encodings["input_ids"].shape[0]
    for _ in range(num_runs):
        start = time.time()
        with torch.no_grad():
            _ = model(**encodings)
        total_time += time.time() - start

    avg_ms = (total_time / num_runs / n_samples) * 1000
    return avg_ms


class Timer:
    """简单计时器"""
    def __init__(self, name: str = ""):
        self.name = name

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        if self.name:
            print(f"[{self.name}] 耗时: {self.elapsed:.2f}s")
