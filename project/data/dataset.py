"""
data/dataset.py
---------------
PyTorch Dataset 封装模块。

定义情感类别与整数索引的双向映射，以及
torch.utils.data.Dataset 兼容的 EmotionDataset 类。
"""

from __future__ import annotations

import logging

import pandas as pd
import torch
from torch.utils.data import Dataset

from data.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)

# ── 情感类别 ↔ 整数索引映射 ──────────────────────────────────────────────────
# 顺序与 predictor.py 中的 EMOTIONS 列表保持一致
LABEL2IDX: dict[str, int] = {
    "喜悦": 0,
    "愤怒": 1,
    "悲伤": 2,
    "惊讶": 3,
    "厌恶": 4,
    "恐惧": 5,
    "中性": 6,
}
IDX2LABEL: dict[int, str] = {v: k for k, v in LABEL2IDX.items()}

# 语言标识 → 整数索引
LANG2IDX: dict[str, int] = {"zh": 0, "vi": 1}


class EmotionDataset(Dataset):
    """
    情感分类数据集，封装文本编码与标签映射。

    Parameters
    ----------
    df : pd.DataFrame
        包含 text / label / language 三列的 DataFrame。
    preprocessor : TextPreprocessor
        已初始化的文本预处理器，用于 tokenize 文本。

    每条样本（通过 __getitem__ 返回）包含：

    - ``input_ids``      : shape (MAX_LENGTH,), dtype=torch.long
    - ``attention_mask`` : shape (MAX_LENGTH,), dtype=torch.long
    - ``label``          : scalar tensor, dtype=torch.long, 值域 [0, 6]
    - ``language_id``    : scalar tensor, dtype=torch.long, 0=zh / 1=vi

    使用示例::

        preprocessor = TextPreprocessor()
        dataset = EmotionDataset(train_df, preprocessor)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
    """

    def __init__(self, df: pd.DataFrame, preprocessor: TextPreprocessor) -> None:
        self._texts: list[str] = df["text"].tolist()
        self._labels: list[int] = [LABEL2IDX[lbl] for lbl in df["label"]]
        self._lang_ids: list[int] = [LANG2IDX[lang] for lang in df["language"]]
        self._preprocessor = preprocessor
        logger.info("EmotionDataset 初始化完成，共 %d 条样本", len(self._texts))

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        按索引返回单条样本。

        Parameters
        ----------
        idx : int
            样本索引，值域 [0, len(dataset) - 1]。

        Returns
        -------
        dict[str, torch.Tensor]
            包含 input_ids / attention_mask / label / language_id 四个字段。
        """
        encoded = self._preprocessor.encode(self._texts[idx])

        return {
            # squeeze 去掉 batch 维度：(1, 128) → (128,)
            "input_ids":      encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label":          torch.tensor(self._labels[idx], dtype=torch.long),
            "language_id":    torch.tensor(self._lang_ids[idx], dtype=torch.long),
        }
