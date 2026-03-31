"""
data/preprocessor.py
--------------------
文本预处理模块。

基于 XLM-RoBERTa tokenizer 对中越双语文本进行分词、编码、
padding / truncation，输出模型可直接消费的张量。

所有序列统一截断或填充至 MAX_LENGTH=128 个 token。
"""

from __future__ import annotations

import logging
from typing import Union

import torch

logger = logging.getLogger(__name__)

# 延迟导入 transformers，避免在未安装时导入整个包就报错
try:
    # transformers 5.x 中 XLMRobertaTokenizerFast 依赖 Pillow>=9.1，
    # 若环境 Pillow 版本过低，回退到 AutoTokenizer（功能等价）
    try:
        from transformers import XLMRobertaTokenizerFast
    except (ImportError, ModuleNotFoundError):
        from transformers import AutoTokenizer as XLMRobertaTokenizerFast  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False
    logger.warning(
        "transformers 未安装，TextPreprocessor 将不可用。"
        "请执行: pip install transformers"
    )


class TextPreprocessor:
    """
    基于 XLM-RoBERTa tokenizer 的文本预处理器。

    Parameters
    ----------
    model_name : str
        HuggingFace 模型名称，默认 "xlm-roberta-base"。
        首次运行时会自动从 HuggingFace Hub 下载 tokenizer 文件。

    Attributes
    ----------
    MAX_LENGTH : int
        所有序列统一的最大长度（含特殊标记），固定为 128。

    使用示例::

        preprocessor = TextPreprocessor()
        encoded = preprocessor.encode("这个产品很好！")
        # encoded["input_ids"].shape == (1, 128)
    """

    MAX_LENGTH: int = 128

    def __init__(self, model_name: str = "xlm-roberta-base") -> None:
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers 未安装，请执行: pip install transformers"
            )
        self.model_name = model_name
        logger.info("正在加载 tokenizer: %s", model_name)
        self._tokenizer = XLMRobertaTokenizerFast.from_pretrained(model_name)
        logger.info("tokenizer 加载完成")

    # ------------------------------------------------------------------ #
    #  公开方法                                                             #
    # ------------------------------------------------------------------ #

    def encode(
        self,
        text: str,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """
        对单条文本进行编码。

        Parameters
        ----------
        text : str
            输入文本（中文或越南语）。
        return_tensors : str
            返回张量类型，默认 "pt"（PyTorch）。

        Returns
        -------
        dict[str, torch.Tensor]
            包含 "input_ids" 和 "attention_mask" 的字典，
            shape 均为 (1, MAX_LENGTH)。
        """
        return self._tokenizer(
            text,
            max_length=self.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors,
        )

    def encode_batch(
        self,
        texts: list[str],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """
        批量编码文本列表。

        Parameters
        ----------
        texts : list[str]
            输入文本列表，长度为 N。
        return_tensors : str
            返回张量类型，默认 "pt"。

        Returns
        -------
        dict[str, torch.Tensor]
            包含 "input_ids" 和 "attention_mask" 的字典，
            shape 均为 (N, MAX_LENGTH)。
        """
        return self._tokenizer(
            texts,
            max_length=self.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors,
        )

    def decode(self, input_ids: Union[torch.Tensor, list[int]]) -> str:
        """
        将 input_ids 解码回文本，自动跳过特殊标记。

        Parameters
        ----------
        input_ids : torch.Tensor | list[int]
            形状为 (seq_len,) 或 (1, seq_len) 的 token id 序列。

        Returns
        -------
        str
            去除 [CLS] / [SEP] / [PAD] 等特殊标记后的原始文本。
        """
        if isinstance(input_ids, torch.Tensor):
            ids = input_ids.squeeze().tolist()
        else:
            ids = input_ids
        return self._tokenizer.decode(ids, skip_special_tokens=True)
