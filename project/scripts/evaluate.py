"""
scripts/evaluate.py
-------------------
模型评估入口脚本。

串联完整评估流程：
    DatasetBuilder.load_raw() → Evaluator.evaluate()
    → Evaluator.save() → Evaluator.print_summary()

使用示例::

    # 从 project/ 目录运行
    python scripts/evaluate.py --test_csv data/test.csv

    # 自定义输出路径
    python scripts/evaluate.py --test_csv data/test.csv --output model/eval_results.json
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# 将 project/ 目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from model.evaluator import Evaluator
from model.predictor import predict_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="中越跨语言细粒度情感分类模型评估脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="data/test.csv",
        help="测试集 CSV 文件路径（需包含 text / label / language 三列）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model/eval_results.json",
        help="评估结果 JSON 文件保存路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("评估参数: %s", vars(args))

    # ── 1. 加载测试集 ──────────────────────────────────────────────────────
    if not os.path.exists(args.test_csv):
        logger.error("测试集文件不存在: '%s'", args.test_csv)
        sys.exit(1)

    test_df = pd.read_csv(args.test_csv)
    required_cols = {"text", "label", "language"}
    missing = required_cols - set(test_df.columns)
    if missing:
        logger.error("测试集缺少必要列: %s", missing)
        sys.exit(1)

    logger.info("测试集加载完成，共 %d 条样本", len(test_df))

    # ── 2. 运行评估 ────────────────────────────────────────────────────────
    evaluator = Evaluator(predictor_fn=predict_batch)
    result = evaluator.evaluate(test_df)

    # ── 3. 保存结果 ────────────────────────────────────────────────────────
    evaluator.save(result, path=args.output)

    # ── 4. 输出摘要 ────────────────────────────────────────────────────────
    evaluator.print_summary(result)


if __name__ == "__main__":
    main()
