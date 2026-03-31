"""
scripts/train.py
----------------
模型训练入口脚本。

串联完整训练流程：
    DatasetBuilder → TextPreprocessor → EmotionDataset → DataLoader → Trainer

使用示例::

    # 从 project/ 目录运行
    python scripts/train.py

    # 自定义参数
    python scripts/train.py --epochs 5 --batch_size 16 --lr 3e-5

    # 指定数据目录和保存路径
    python scripts/train.py --data_dir data --save_path model/weights/best_model.pt
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# 将 project/ 目录加入 Python 路径，支持从任意位置运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import DataLoader

from data.builder import DatasetBuilder
from data.dataset import EmotionDataset
from data.preprocessor import TextPreprocessor
from model.trainer import Trainer, TrainerConfig
from model.xlm_roberta import XLMRobertaEmotionClassifier

# 配置日志格式
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="中越跨语言细粒度情感分类模型训练脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="最大训练轮数",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="训练和验证的批大小",
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5,
        help="AdamW 学习率",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="AdamW 权重衰减",
    )
    parser.add_argument(
        "--emotion_loss_weight", type=float, default=1.0,
        help="情感分类损失权重",
    )
    parser.add_argument(
        "--adversarial_loss_weight", type=float, default=0.1,
        help="语言对抗损失权重",
    )
    parser.add_argument(
        "--patience", type=int, default=3,
        help="早停耐心值（连续多少个 epoch 未提升则停止）",
    )
    parser.add_argument(
        "--save_path", type=str, default="model/weights/best_model.pt",
        help="最优模型权重保存路径",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="数据目录（包含 train.csv / val.csv）",
    )
    parser.add_argument(
        "--model_name", type=str, default="xlm-roberta-base",
        help="HuggingFace 预训练模型名称",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="计算设备（auto 自动选择）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("训练参数: %s", vars(args))

    # ── 1. 加载数据集 ──────────────────────────────────────────────────────
    logger.info("正在加载数据集，data_dir='%s'", args.data_dir)
    builder = DatasetBuilder(raw_dir=os.path.join(args.data_dir, "raw"))

    # 直接读取已划分好的 train.csv / val.csv（由 DatasetBuilder.save_splits 生成）
    import pandas as pd
    train_csv = os.path.join(args.data_dir, "train.csv")
    val_csv   = os.path.join(args.data_dir, "val.csv")

    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        logger.info("未找到预划分数据集，正在从 raw/ 目录重新构建...")
        train_df, val_df, _ = builder.build()
        builder.save_splits(train_df, val_df, _, output_dir=args.data_dir)
    else:
        train_df = pd.read_csv(train_csv)
        val_df   = pd.read_csv(val_csv)

    logger.info("训练集: %d 条，验证集: %d 条", len(train_df), len(val_df))

    # ── 2. 初始化预处理器 ──────────────────────────────────────────────────
    preprocessor = TextPreprocessor(model_name=args.model_name)

    # ── 3. 构建 Dataset 和 DataLoader ─────────────────────────────────────
    train_dataset = EmotionDataset(train_df, preprocessor)
    val_dataset   = EmotionDataset(val_df, preprocessor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows 兼容性，可按需调整
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ── 4. 初始化模型 ──────────────────────────────────────────────────────
    model = XLMRobertaEmotionClassifier(model_name=args.model_name)

    # ── 5. 配置并启动训练 ──────────────────────────────────────────────────
    config = TrainerConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        emotion_loss_weight=args.emotion_loss_weight,
        adversarial_loss_weight=args.adversarial_loss_weight,
        patience=args.patience,
        save_path=args.save_path,
        device=args.device,
    )

    trainer = Trainer(model, config, train_loader, val_loader)
    result = trainer.train()

    # ── 6. 输出训练结果摘要 ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("训练完成")
    logger.info("  最优验证集宏平均 F1 : %.4f", result.best_macro_f1)
    logger.info("  最优 epoch          : %d", result.best_epoch)
    logger.info("  模型保存路径        : %s", result.save_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
