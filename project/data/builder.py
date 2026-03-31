"""
data/builder.py
---------------
数据集构建模块。

负责从 data/raw/ 目录下的原始 CSV 文件加载、合并、清洗、去重，
并按 70/15/15 比例进行分层划分，最终保存为 train.csv / val.csv / test.csv。

原始 CSV 格式要求：
    text     : 文本内容（非空字符串）
    label    : 情感类别，必须是 EMOTIONS 中的一个值
    language : 语言标识，"zh"（中文）或 "vi"（越南语）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

# 与 predictor.py 保持一致的情感类别列表
EMOTIONS: list[str] = ["喜悦", "愤怒", "悲伤", "惊讶", "厌恶", "恐惧", "中性"]
LANGUAGES: list[str] = ["zh", "vi"]
REQUIRED_COLUMNS: list[str] = ["text", "label", "language"]

logger = logging.getLogger(__name__)


class DataFormatError(ValueError):
    """原始数据格式不符合预期时抛出。"""


class DatasetBuilder:
    """
    从 raw_dir 目录下的 CSV 文件构建标准化数据集。

    使用示例::

        builder = DatasetBuilder(raw_dir="project/data/raw")
        train_df, val_df, test_df = builder.build()
        builder.save_splits(train_df, val_df, test_df, output_dir="project/data")
        print(builder.statistics(train_df))
    """

    def __init__(self, raw_dir: str = "data/raw") -> None:
        self.raw_dir = Path(raw_dir)

    # ------------------------------------------------------------------ #
    #  公开方法                                                             #
    # ------------------------------------------------------------------ #

    def load_raw(self, filename: str) -> pd.DataFrame:
        """
        加载单个原始 CSV 文件并校验格式。

        Parameters
        ----------
        filename : str
            相对于 raw_dir 的文件名，例如 "zh_emotions.csv"。

        Returns
        -------
        pd.DataFrame
            包含 text / label / language 三列的 DataFrame。

        Raises
        ------
        FileNotFoundError
            文件不存在时。
        DataFormatError
            缺少必要列或 label / language 值不合法时。
        """
        path = self.raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"加载数据文件失败: path='{path}', 原因: 文件不存在"
            )

        df = pd.read_csv(path, dtype=str)

        # 校验必要列
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise DataFormatError(
                f"加载数据文件失败: path='{path}', "
                f"原因: 缺少必要列 {missing}"
            )

        # 校验 label 合法性
        invalid_labels = set(df["label"].dropna().unique()) - set(EMOTIONS)
        if invalid_labels:
            raise DataFormatError(
                f"加载数据文件失败: path='{path}', "
                f"原因: 存在非法 label 值 {invalid_labels}，"
                f"合法值为 {EMOTIONS}"
            )

        # 校验 language 合法性
        invalid_langs = set(df["language"].dropna().unique()) - set(LANGUAGES)
        if invalid_langs:
            raise DataFormatError(
                f"加载数据文件失败: path='{path}', "
                f"原因: 存在非法 language 值 {invalid_langs}，"
                f"合法值为 {LANGUAGES}"
            )

        logger.info("已加载 '%s'，共 %d 条记录", path, len(df))
        return df

    def build(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
        filenames: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        执行完整的数据集构建流程：
        1. 加载 raw_dir 下所有（或指定的）CSV 文件
        2. 合并、去除空文本、按 text 字段去重
        3. 按 label + language 联合分层划分

        Parameters
        ----------
        train_ratio, val_ratio, test_ratio : float
            三个划分的比例，三者之和应为 1.0。
        random_seed : int
            随机种子，保证可复现性。
        filenames : list[str] | None
            指定要加载的文件名列表；为 None 时加载 raw_dir 下所有 .csv 文件。

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
            "train_ratio + val_ratio + test_ratio 必须等于 1.0"
        )

        # 1. 加载所有文件
        if filenames is None:
            filenames = [f.name for f in self.raw_dir.glob("*.csv")]
        if not filenames:
            raise FileNotFoundError(
                f"raw_dir='{self.raw_dir}' 下未找到任何 CSV 文件"
            )

        frames = [self.load_raw(fn) for fn in filenames]
        df = pd.concat(frames, ignore_index=True)

        # 2. 清洗：去除空文本、去重
        df = df.dropna(subset=["text", "label", "language"])
        df["text"] = df["text"].str.strip()
        df = df[df["text"] != ""]
        df = df.drop_duplicates(subset=["text"])
        df = df.reset_index(drop=True)

        logger.info("合并后共 %d 条（去重后）", len(df))

        # 3. 分层划分：先分出 test，再从剩余中分出 val
        # stratify 键：label + language 联合
        stratify_key = df["label"] + "_" + df["language"]

        train_val_df, test_df = train_test_split(
            df,
            test_size=test_ratio,
            stratify=stratify_key,
            random_state=random_seed,
        )

        # 在 train+val 中再分出 val
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        stratify_key_tv = train_val_df["label"] + "_" + train_val_df["language"]

        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio_adjusted,
            stratify=stratify_key_tv,
            random_state=random_seed,
        )

        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        logger.info(
            "数据集划分完成：train=%d, val=%d, test=%d",
            len(train_df), len(val_df), len(test_df),
        )
        return train_df, val_df, test_df

    def statistics(self, df: pd.DataFrame) -> dict[str, dict[str, int]]:
        """
        统计各语言各情感类别的样本数量。

        Parameters
        ----------
        df : pd.DataFrame
            包含 label / language 列的 DataFrame。

        Returns
        -------
        dict[str, dict[str, int]]
            格式：{"zh": {"喜悦": N, "愤怒": N, ...}, "vi": {...}}
        """
        result: dict[str, dict[str, int]] = {lang: {} for lang in LANGUAGES}
        for lang in LANGUAGES:
            lang_df = df[df["language"] == lang]
            for emotion in EMOTIONS:
                result[lang][emotion] = int(
                    (lang_df["label"] == emotion).sum()
                )
        return result

    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str = "data",
    ) -> None:
        """
        将三个划分保存为 CSV 文件。

        Parameters
        ----------
        output_dir : str
            输出目录，会自动创建（若不存在）。
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            dest = out / f"{split_name}.csv"
            split_df[REQUIRED_COLUMNS].to_csv(dest, index=False, encoding="utf-8-sig")
            logger.info("已保存 '%s'，共 %d 条", dest, len(split_df))
