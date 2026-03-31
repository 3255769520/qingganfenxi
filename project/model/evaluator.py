"""
model/evaluator.py
------------------
模型评估模块。

在测试集上对中文和越南语样本分别计算：
    - 各情感类别的精确率（Precision）、召回率（Recall）、F1 值
    - 宏平均精确率、召回率、F1
    - 7×7 混淆矩阵

评估结果以 JSON 格式保存，供可视化页面读取。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import (
        confusion_matrix,
        precision_recall_fscore_support,
    )
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn 未安装，Evaluator 将不可用。")

# 情感类别列表（与 predictor.py 保持一致）
EMOTIONS: list[str] = ["喜悦", "愤怒", "悲伤", "惊讶", "厌恶", "恐惧", "中性"]


# ══════════════════════════════════════════════════════════════════════════════
#  数据类定义
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PerClassMetrics:
    """单个情感类别的评估指标。"""
    precision: float
    recall: float
    f1: float


@dataclass
class LangEvalResult:
    """单语言（中文或越南语）的完整评估结果。"""
    per_class: dict[str, PerClassMetrics]
    """各情感类别的指标，键为情感类别名。"""

    macro: PerClassMetrics
    """宏平均指标（对所有类别取算术平均）。"""

    confusion_matrix: list[list[int]]
    """7×7 混淆矩阵，行为真实标签，列为预测标签，顺序与 EMOTIONS 一致。"""


@dataclass
class EvalResult:
    """完整评估结果，包含中文和越南语两个语言的结果。"""
    zh: LangEvalResult
    vi: LangEvalResult
    overall_macro_f1: float
    """整体宏平均 F1（中文和越南语宏平均 F1 的算术平均）。"""

    generated_at: str
    """评估结果生成时间，ISO 8601 格式。"""


# ══════════════════════════════════════════════════════════════════════════════
#  Evaluator
# ══════════════════════════════════════════════════════════════════════════════

class Evaluator:
    """
    在测试集上运行完整评估，生成结构化指标报告。

    Parameters
    ----------
    predictor_fn : Callable[[list[str]], list[dict]]
        批量推理函数，接受文本列表，返回等长的预测结果列表。
        每个结果字典需包含 "label" 字段。
    emotions : list[str]
        情感类别列表，默认使用全局 EMOTIONS。

    使用示例::

        from model.predictor import predict_batch
        evaluator = Evaluator(predictor_fn=predict_batch)
        result = evaluator.evaluate(test_df)
        evaluator.save(result)
        evaluator.print_summary(result)
    """

    def __init__(
        self,
        predictor_fn: Callable[[list[str]], list[dict]],
        emotions: list[str] = EMOTIONS,
    ) -> None:
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn 未安装，请执行: pip install scikit-learn")
        self.predictor_fn = predictor_fn
        self.emotions = emotions

    # ------------------------------------------------------------------ #
    #  公开方法                                                             #
    # ------------------------------------------------------------------ #

    def evaluate(self, test_df: pd.DataFrame) -> EvalResult:
        """
        对测试集执行推理并计算评估指标。

        Parameters
        ----------
        test_df : pd.DataFrame
            包含 text / label / language 三列的测试集 DataFrame。

        Returns
        -------
        EvalResult
            包含中文和越南语各自的评估结果。
        """
        zh_result = self._evaluate_language(test_df, lang_code="zh")
        vi_result = self._evaluate_language(test_df, lang_code="vi")

        overall_macro_f1 = (zh_result.macro.f1 + vi_result.macro.f1) / 2.0

        return EvalResult(
            zh=zh_result,
            vi=vi_result,
            overall_macro_f1=round(overall_macro_f1, 4),
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    def save(
        self,
        result: EvalResult,
        path: str = "model/eval_results.json",
    ) -> None:
        """
        将评估结果序列化为 JSON 并保存。

        Parameters
        ----------
        result : EvalResult
            评估结果实例。
        path : str
            输出文件路径，父目录不存在时自动创建。
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = _eval_result_to_dict(result)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("评估结果已保存至: %s", path)

    def load(self, path: str = "model/eval_results.json") -> EvalResult:
        """
        从 JSON 文件反序列化评估结果。

        Parameters
        ----------
        path : str
            JSON 文件路径。

        Returns
        -------
        EvalResult
            反序列化后的评估结果实例。

        Raises
        ------
        FileNotFoundError
            文件不存在时。
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"评估结果文件不存在: path='{path}'"
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return _dict_to_eval_result(data)

    def print_summary(self, result: EvalResult) -> None:
        """
        将评估摘要输出至控制台。

        输出内容：宏平均 F1（中文）、宏平均 F1（越南语）、整体宏平均 F1。
        """
        print("=" * 50)
        print("模型评估结果摘要")
        print("=" * 50)
        print(f"  中文   宏平均 F1 : {result.zh.macro.f1:.4f}")
        print(f"  越南语 宏平均 F1 : {result.vi.macro.f1:.4f}")
        print(f"  整体   宏平均 F1 : {result.overall_macro_f1:.4f}")
        print(f"  生成时间         : {result.generated_at}")
        print("=" * 50)

    # ------------------------------------------------------------------ #
    #  内部方法                                                             #
    # ------------------------------------------------------------------ #

    def _evaluate_language(
        self,
        test_df: pd.DataFrame,
        lang_code: str,
    ) -> LangEvalResult:
        """
        对单语言子集执行推理并计算指标。

        Parameters
        ----------
        test_df : pd.DataFrame
            完整测试集。
        lang_code : str
            语言代码，"zh" 或 "vi"。

        Returns
        -------
        LangEvalResult
        """
        lang_df = test_df[test_df["language"] == lang_code].reset_index(drop=True)
        if lang_df.empty:
            logger.warning("测试集中没有 language='%s' 的样本", lang_code)
            return _empty_lang_result(self.emotions)

        texts = lang_df["text"].tolist()
        true_labels = lang_df["label"].tolist()

        logger.info("正在评估 language='%s'，共 %d 条样本...", lang_code, len(texts))
        predictions = self.predictor_fn(texts)
        pred_labels = [p["label"] for p in predictions]

        # 计算各类别指标
        precision_arr, recall_arr, f1_arr, _ = precision_recall_fscore_support(
            true_labels,
            pred_labels,
            labels=self.emotions,
            average=None,
            zero_division=0,
        )

        per_class: dict[str, PerClassMetrics] = {}
        for i, emotion in enumerate(self.emotions):
            per_class[emotion] = PerClassMetrics(
                precision=round(float(precision_arr[i]), 4),
                recall=round(float(recall_arr[i]), 4),
                f1=round(float(f1_arr[i]), 4),
            )

        # 宏平均
        macro = PerClassMetrics(
            precision=round(float(precision_arr.mean()), 4),
            recall=round(float(recall_arr.mean()), 4),
            f1=round(float(f1_arr.mean()), 4),
        )

        # 混淆矩阵
        cm = confusion_matrix(true_labels, pred_labels, labels=self.emotions)
        cm_list: list[list[int]] = cm.tolist()

        logger.info(
            "language='%s' 评估完成，宏平均 F1=%.4f",
            lang_code, macro.f1,
        )
        return LangEvalResult(
            per_class=per_class,
            macro=macro,
            confusion_matrix=cm_list,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  序列化 / 反序列化辅助函数
# ══════════════════════════════════════════════════════════════════════════════

def _eval_result_to_dict(result: EvalResult) -> dict:
    """将 EvalResult 转换为可 JSON 序列化的字典。"""
    def lang_to_dict(lang_result: LangEvalResult) -> dict:
        return {
            "per_class": {
                emotion: asdict(metrics)
                for emotion, metrics in lang_result.per_class.items()
            },
            "macro": asdict(lang_result.macro),
            "confusion_matrix": lang_result.confusion_matrix,
        }

    return {
        "zh": lang_to_dict(result.zh),
        "vi": lang_to_dict(result.vi),
        "overall_macro_f1": result.overall_macro_f1,
        "generated_at": result.generated_at,
    }


def _dict_to_eval_result(data: dict) -> EvalResult:
    """将字典反序列化为 EvalResult。"""
    def dict_to_lang(lang_data: dict) -> LangEvalResult:
        per_class = {
            emotion: PerClassMetrics(**metrics)
            for emotion, metrics in lang_data["per_class"].items()
        }
        macro = PerClassMetrics(**lang_data["macro"])
        return LangEvalResult(
            per_class=per_class,
            macro=macro,
            confusion_matrix=lang_data["confusion_matrix"],
        )

    return EvalResult(
        zh=dict_to_lang(data["zh"]),
        vi=dict_to_lang(data["vi"]),
        overall_macro_f1=data["overall_macro_f1"],
        generated_at=data["generated_at"],
    )


def _empty_lang_result(emotions: list[str]) -> LangEvalResult:
    """返回全零的空评估结果（当某语言无测试样本时使用）。"""
    per_class = {e: PerClassMetrics(0.0, 0.0, 0.0) for e in emotions}
    return LangEvalResult(
        per_class=per_class,
        macro=PerClassMetrics(0.0, 0.0, 0.0),
        confusion_matrix=[[0] * len(emotions) for _ in emotions],
    )
