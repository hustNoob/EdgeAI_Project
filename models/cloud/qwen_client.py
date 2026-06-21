"""
云端大模型模块 - Qwen2-7B-Instruct (通过阿里云百炼 DashScope API)

职责:
1. 作为 ICL (上下文学习) 推理引擎，对文本做 few-shot 情感分类
2. 为端侧小模型生成软标签 (soft labels) 用于知识迁移
"""
import time
import json
from typing import List, Tuple, Dict, Optional

import requests


class QwenClient:
    """
    阿里云百炼 Qwen API 客户端
    用于云端上下文学习 (ICL) 推理
    """

    API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

    def __init__(self, api_key: str, model_name: str = "qwen-plus",
                 temperature: float = 0.0, max_tokens: int = 64,
                 batch_delay: float = 0.5):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_delay = batch_delay

        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        # 统计
        self.total_calls = 0
        self.total_tokens = 0

    def _call_api(self, messages: List[Dict]) -> str:
        """调用 DashScope 兼容 OpenAI 接口"""
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        try:
            response = requests.post(
                self.API_URL, headers=self.headers,
                json=payload, timeout=30
            )
            response.raise_for_status()
            result = response.json()

            self.total_calls += 1
            if "usage" in result:
                self.total_tokens += result["usage"].get("total_tokens", 0)

            return result["choices"][0]["message"]["content"].strip()

        except requests.exceptions.RequestException as e:
            print(f"API调用失败: {e}")
            return ""

    def build_icl_prompt(self, examples: List[Tuple[str, int]],
                         query_text: str) -> List[Dict]:
        """
        构建 ICL few-shot 分类 prompt

        Args:
            examples: [(text, label), ...] 少样本示例
            query_text: 待分类文本

        Returns:
            OpenAI 格式的 messages 列表
        """
        label_name = {0: "negative", 1: "positive"}

        # 系统提示
        system_msg = (
            "You are a sentiment analysis assistant. "
            "Classify the sentiment of the given text as 'positive' or 'negative'. "
            "Reply with ONLY one word: positive or negative."
        )

        # 构建 few-shot 示例
        example_text = ""
        for text, label in examples:
            example_text += f"Text: {text}\nSentiment: {label_name[label]}\n\n"

        # 待分类文本
        user_msg = f"{example_text}Text: {query_text}\nSentiment:"

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]
        return messages

    def classify_single(self, examples: List[Tuple[str, int]],
                        query_text: str) -> int:
        """
        用 ICL 对单条文本做情感分类

        Returns:
            0 (negative) 或 1 (positive), 解析失败返回 -1
        """
        messages = self.build_icl_prompt(examples, query_text)
        response = self._call_api(messages)

        response_lower = response.lower().strip()
        if "positive" in response_lower:
            return 1
        elif "negative" in response_lower:
            return 0
        else:
            print(f"  [警告] 无法解析响应: '{response}'")
            return -1

    def classify_batch(self, examples: List[Tuple[str, int]],
                       texts: List[str],
                       true_labels: Optional[List[int]] = None,
                       verbose: bool = True) -> Dict:
        """
        批量 ICL 分类

        Returns:
            {
                "predictions": [int, ...],
                "accuracy": float (if true_labels provided),
                "total_calls": int,
                "total_tokens": int
            }
        """
        predictions = []
        correct = 0
        total = 0
        failed = 0

        for i, text in enumerate(texts):
            pred = self.classify_single(examples, text)
            predictions.append(pred)

            if pred == -1:
                failed += 1
            elif true_labels is not None:
                total += 1
                if pred == true_labels[i]:
                    correct += 1

            if verbose and (i + 1) % 20 == 0:
                acc_str = f", 当前准确率: {100.0 * correct / max(total, 1):.1f}%" if true_labels else ""
                print(f"  ICL 进度: {i + 1}/{len(texts)}{acc_str}")

            # 限流
            if self.batch_delay > 0:
                time.sleep(self.batch_delay)

        result = {
            "predictions": predictions,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "failed": failed
        }

        if true_labels is not None:
            result["accuracy"] = 100.0 * correct / max(total, 1)
            result["correct"] = correct
            result["total_evaluated"] = total

        return result

    def generate_soft_labels(self, examples: List[Tuple[str, int]],
                             texts: List[str],
                             verbose: bool = True) -> List[int]:
        """
        用云端大模型为端侧训练数据生成伪标签 (用于知识迁移)

        这是 ICL 方法增强端侧模型的核心：
        云端 Qwen 通过 few-shot 对大量无标签/少标签数据做标注，
        端侧 TinyBERT 用这些标注数据训练

        Returns:
            pseudo_labels: [int, ...] 每条文本的伪标签
        """
        if verbose:
            print(f"云端 Qwen 正在生成伪标签 (共 {len(texts)} 条)...")

        result = self.classify_batch(examples, texts, verbose=verbose)
        pseudo_labels = result["predictions"]

        # 将解析失败的标记为 -1，后续训练时过滤
        valid = sum(1 for l in pseudo_labels if l != -1)
        if verbose:
            print(f"伪标签生成完成: {valid}/{len(texts)} 有效 "
                  f"(API调用: {result['total_calls']}, "
                  f"Token消耗: {result['total_tokens']})")

        return pseudo_labels

    def get_stats(self) -> Dict:
        """返回 API 使用统计"""
        return {
            "total_api_calls": self.total_calls,
            "total_tokens": self.total_tokens
        }
