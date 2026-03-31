"""
model/predictor.py
------------------
模型推理接口。

对外暴露的接口与原 mock 版本完全兼容，可视化页面无需修改：
    - EMOTIONS        : 情感类别列表
    - EMOTION_COLORS  : 情感 → 颜色映射
    - detect_language : 语言检测函数
    - predict_single  : 单文本推理
    - predict_batch   : 批量文本推理

推理策略：
    1. 首次调用时尝试从 WEIGHTS_PATH 加载真实模型（单例模式）
    2. 若权重文件不存在，记录 warning 并回退至 mock 随机推理，保证前端不崩溃
    3. 空白输入直接返回"中性"，不经过模型
"""

from __future__ import annotations

import logging
import os
import random
import sys

import torch
import torch.nn.functional as F

# 将 project/ 目录加入路径，支持从 pages/ 子目录导入
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

# ── 对外接口常量（与原 mock 版本保持一致）────────────────────────────────────

EMOTIONS: list[str] = ["喜悦", "愤怒", "悲伤", "惊讶", "厌恶", "恐惧", "中性"]

EMOTION_COLORS: dict[str, str] = {
    "喜悦": "#FFD700",
    "愤怒": "#FF4444",
    "悲伤": "#4A90D9",
    "惊讶": "#FF9500",
    "厌恶": "#8B4513",
    "恐惧": "#6A0DAD",
    "中性": "#888888",
}

# 模型权重路径（相对于 project/ 目录）
_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights",
    "best_model.pt",
)


# ══════════════════════════════════════════════════════════════════════════════
#  语言检测
# ══════════════════════════════════════════════════════════════════════════════

def detect_language(text: str) -> str:
    """
    简单语言检测：含中文字符（CJK 统一汉字区）判断为中文，否则为越南语。

    Parameters
    ----------
    text : str
        输入文本。

    Returns
    -------
    str
        "中文" 或 "越南语"。
    """
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            return "中文"
    return "越南语"


# ══════════════════════════════════════════════════════════════════════════════
#  单例模型加载器
# ══════════════════════════════════════════════════════════════════════════════

class _ModelSingleton:
    """
    单例模式的模型加载器。

    首次调用 get() 时尝试加载真实模型；
    若权重文件不存在，返回 None 并触发 mock 回退。
    后续调用直接复用已加载的实例，避免重复加载开销。
    """

    _model: object = None          # XLMRobertaEmotionClassifier | None
    _preprocessor: object = None   # TextPreprocessor | None
    _initialized: bool = False

    @classmethod
    def get(cls) -> tuple[object | None, object | None]:
        """
        获取 (model, preprocessor) 元组。

        Returns
        -------
        tuple
            (XLMRobertaEmotionClassifier | None, TextPreprocessor | None)
            任一为 None 时表示真实模型不可用，应回退 mock。
        """
        if cls._initialized:
            return cls._model, cls._preprocessor

        cls._initialized = True

        # 检查权重文件是否存在
        if not os.path.exists(_WEIGHTS_PATH):
            logger.warning(
                "模型权重文件不存在: '%s'，将使用 mock 随机推理。"
                "训练完成后请将权重文件放置于该路径。",
                _WEIGHTS_PATH,
            )
            return None, None

        # 尝试加载真实模型
        try:
            from data.preprocessor import TextPreprocessor
            from model.xlm_roberta import XLMRobertaEmotionClassifier

            logger.info("正在加载推理模型，权重路径: '%s'", _WEIGHTS_PATH)
            preprocessor = TextPreprocessor()
            model = XLMRobertaEmotionClassifier()
            model.load_weights(_WEIGHTS_PATH)
            model.eval()

            cls._model = model
            cls._preprocessor = preprocessor
            logger.info("推理模型加载完成")

        except Exception as exc:
            logger.error(
                "加载推理模型失败: %s，将回退至 mock 推理。", exc
            )
            cls._model = None
            cls._preprocessor = None

        return cls._model, cls._preprocessor


# ══════════════════════════════════════════════════════════════════════════════
#  推理函数
# ══════════════════════════════════════════════════════════════════════════════

def predict_single(text: str) -> dict:
    """
    单文本情感预测。

    Parameters
    ----------
    text : str
        输入文本（中文或越南语）。空白输入直接返回"中性"。

    Returns
    -------
    dict
        {
            "label":      str,              # 最高概率情感类别
            "confidence": float,            # 最高概率值，值域 [0, 1]
            "scores":     dict[str, float], # 所有类别概率，和为 1.0
            "language":   str,              # "中文" 或 "越南语"
        }
    """
    language = detect_language(text)

    # 空白输入：直接返回中性
    if not text.strip():
        scores = {e: 0.0 for e in EMOTIONS}
        scores["中性"] = 1.0
        return {
            "label":      "中性",
            "confidence": 1.0,
            "scores":     scores,
            "language":   language,
        }

    model, preprocessor = _ModelSingleton.get()

    # 真实模型推理
    if model is not None and preprocessor is not None:
        return _infer_single(text, language, model, preprocessor)

    # 回退：mock 随机推理
    return _mock_single(text, language)


def predict_batch(texts: list[str]) -> list[dict]:
    """
    批量文本情感预测。

    Parameters
    ----------
    texts : list[str]
        输入文本列表，长度为 N。

    Returns
    -------
    list[dict]
        与输入等长的预测结果列表（长度不变性保证）。
    """
    if not texts:
        return []

    model, preprocessor = _ModelSingleton.get()

    if model is not None and preprocessor is not None:
        return _infer_batch(texts, model, preprocessor)

    # 回退：逐条 mock 推理
    return [predict_single(t) for t in texts]


# ══════════════════════════════════════════════════════════════════════════════
#  内部推理实现
# ══════════════════════════════════════════════════════════════════════════════

def _infer_single(
    text: str,
    language: str,
    model: object,
    preprocessor: object,
) -> dict:
    """使用真实模型对单条文本推理。"""
    encoded = preprocessor.encode(text)
    input_ids      = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        emotion_logits, _ = model(input_ids, attention_mask)

    probs = F.softmax(emotion_logits, dim=-1).squeeze(0)  # (7,)
    scores = {e: round(probs[i].item(), 4) for i, e in enumerate(EMOTIONS)}
    label = max(scores, key=scores.get)

    return {
        "label":      label,
        "confidence": scores[label],
        "scores":     scores,
        "language":   language,
    }


def _infer_batch(
    texts: list[str],
    model: object,
    preprocessor: object,
) -> list[dict]:
    """使用真实模型对批量文本推理（一次前向传播）。"""
    languages = [detect_language(t) for t in texts]

    # 处理空白文本：先标记，再统一推理非空文本
    non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
    non_empty_texts   = [texts[i] for i in non_empty_indices]

    # 初始化结果（默认中性）
    results: list[dict] = []
    for i, text in enumerate(texts):
        if not text.strip():
            scores = {e: 0.0 for e in EMOTIONS}
            scores["中性"] = 1.0
            results.append({
                "label":      "中性",
                "confidence": 1.0,
                "scores":     scores,
                "language":   languages[i],
            })
        else:
            results.append({})  # 占位，后续填充

    if not non_empty_texts:
        return results

    # 批量编码
    encoded = preprocessor.encode_batch(non_empty_texts)
    input_ids      = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        emotion_logits, _ = model(input_ids, attention_mask)

    probs_batch = F.softmax(emotion_logits, dim=-1)  # (N, 7)

    for rank, orig_idx in enumerate(non_empty_indices):
        probs = probs_batch[rank]
        scores = {e: round(probs[i].item(), 4) for i, e in enumerate(EMOTIONS)}
        label = max(scores, key=scores.get)
        results[orig_idx] = {
            "label":      label,
            "confidence": scores[label],
            "scores":     scores,
            "language":   languages[orig_idx],
        }

    return results


def _mock_single(text: str, language: str) -> dict:
    """Mock 随机推理（权重不存在时的回退实现）。"""
    raw = {e: random.random() for e in EMOTIONS}
    total = sum(raw.values())
    # 先归一化，最后一个类别用 1 - 其余之和，保证精确归一化
    emotions = list(EMOTIONS)
    probs = [raw[e] / total for e in emotions]
    probs[-1] = 1.0 - sum(probs[:-1])
    scores = {e: round(probs[i], 4) for i, e in enumerate(emotions)}
    # 修正最后一个值确保精确归一化
    scores[emotions[-1]] = round(1.0 - sum(scores[e] for e in emotions[:-1]), 4)
    label = max(scores, key=scores.get)
    return {
        "label":      label,
        "confidence": scores[label],
        "scores":     scores,
        "language":   language,
    }
