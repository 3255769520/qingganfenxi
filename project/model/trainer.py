"""
model/trainer.py
----------------
模型训练模块。

实现端到端训练循环，包含：
- 加权损失计算（情感分类损失 + 语言对抗损失）
- 验证集宏平均 F1 评估
- 早停策略（连续 patience 个 epoch 未提升则终止）
- 最优模型自动保存
- NaN 损失检测与异常终止
- GPU / CPU 自动设备选择
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# 延迟导入 sklearn，避免未安装时整体报错
try:
    from sklearn.metrics import f1_score as sklearn_f1
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn 未安装，Trainer 将不可用。")


class TrainingError(RuntimeError):
    """训练过程中出现不可恢复错误时抛出。"""


# ══════════════════════════════════════════════════════════════════════════════
#  配置与结果数据类
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainerConfig:
    """
    训练超参数配置。

    所有字段均有合理默认值，可通过命令行参数覆盖。
    """
    epochs: int = 10
    """最大训练轮数。"""

    batch_size: int = 32
    """训练批大小（DataLoader 的 batch_size 由外部传入，此字段仅作记录）。"""

    lr: float = 2e-5
    """AdamW 学习率。"""

    weight_decay: float = 0.01
    """AdamW 权重衰减系数。"""

    emotion_loss_weight: float = 1.0
    """情感分类损失的权重系数。"""

    adversarial_loss_weight: float = 0.1
    """语言对抗损失的权重系数。"""

    patience: int = 3
    """早停耐心值：验证集宏平均 F1 连续 patience 个 epoch 未提升时终止训练。"""

    save_path: str = "model/weights/best_model.pt"
    """最优模型权重保存路径。"""

    device: str = "auto"
    """
    计算设备。
    - "auto"：优先使用 GPU（若可用），否则使用 CPU
    - "cpu"：强制使用 CPU
    - "cuda"：强制使用 GPU
    """


@dataclass
class TrainResult:
    """训练结束后返回的结果摘要。"""
    best_macro_f1: float
    """验证集上达到的最优宏平均 F1 值。"""

    best_epoch: int
    """取得最优 F1 的 epoch 编号（从 1 开始）。"""

    save_path: str
    """最优模型权重的保存路径。"""


# ══════════════════════════════════════════════════════════════════════════════
#  Trainer
# ══════════════════════════════════════════════════════════════════════════════

class Trainer:
    """
    端到端训练器。

    Parameters
    ----------
    model : XLMRobertaEmotionClassifier
        待训练的模型实例。
    config : TrainerConfig
        训练超参数配置。
    train_loader : DataLoader
        训练集 DataLoader。
    val_loader : DataLoader
        验证集 DataLoader。

    使用示例::

        config = TrainerConfig(epochs=5, lr=2e-5)
        trainer = Trainer(model, config, train_loader, val_loader)
        result = trainer.train()
        print(f"最优 F1: {result.best_macro_f1:.4f}，epoch {result.best_epoch}")
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> None:
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn 未安装，请执行: pip install scikit-learn")

        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        # 设备选择
        self.device = self._resolve_device(config.device)
        logger.info("训练设备: %s", self.device)
        self.model.to(self.device)

        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # 损失函数
        self._emotion_criterion = nn.CrossEntropyLoss()
        self._lang_criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------ #
    #  公开方法                                                             #
    # ------------------------------------------------------------------ #

    def train(self) -> TrainResult:
        """
        执行完整训练流程。

        Returns
        -------
        TrainResult
            包含最优 F1、最优 epoch 和模型保存路径。
        """
        best_f1: float = -1.0
        best_epoch: int = 0
        no_improve_count: int = 0

        for epoch in range(1, self.config.epochs + 1):
            # 训练一个 epoch
            train_loss = self._train_epoch(epoch)

            # 验证集评估
            val_f1 = self._validate()
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_macro_f1=%.4f",
                epoch, self.config.epochs, train_loss, val_f1,
            )

            # 保存最优模型
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                no_improve_count = 0
                self.model.save_weights(self.config.save_path)
                logger.info("  ✓ 新最优 F1=%.4f，模型已保存至 '%s'", best_f1, self.config.save_path)
            else:
                no_improve_count += 1
                logger.info(
                    "  ✗ F1 未提升（连续 %d/%d 次）",
                    no_improve_count, self.config.patience,
                )

            # 早停检查
            if no_improve_count >= self.config.patience:
                logger.info(
                    "早停触发：连续 %d 个 epoch 验证集 F1 未提升，终止训练。",
                    self.config.patience,
                )
                break

        logger.info(
            "训练结束 | 最优 val_macro_f1=%.4f（epoch %d）| 权重路径: %s",
            best_f1, best_epoch, self.config.save_path,
        )
        return TrainResult(
            best_macro_f1=best_f1,
            best_epoch=best_epoch,
            save_path=self.config.save_path,
        )

    # ------------------------------------------------------------------ #
    #  内部方法                                                             #
    # ------------------------------------------------------------------ #

    def _train_epoch(self, epoch: int) -> float:
        """
        执行单个 epoch 的训练。

        Parameters
        ----------
        epoch : int
            当前 epoch 编号（从 1 开始），用于日志和 NaN 报错。

        Returns
        -------
        float
            该 epoch 的平均训练损失。
        """
        self.model.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(self.train_loader):
            input_ids      = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels         = batch["label"].to(self.device)
            language_ids   = batch["language_id"].to(self.device)

            self.optimizer.zero_grad()

            emotion_logits, lang_logits = self.model(input_ids, attention_mask)

            loss = self._compute_loss(
                emotion_logits, lang_logits, labels, language_ids
            )

            # NaN 损失检测
            if torch.isnan(loss):
                msg = (
                    f"NaN 损失: epoch={epoch}, batch={batch_idx}，"
                    "请检查学习率或数据是否存在异常。"
                )
                logger.error(msg)
                raise TrainingError(msg)

            loss.backward()
            # 梯度裁剪，防止梯度爆炸
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / max(len(self.train_loader), 1)

    def _validate(self) -> float:
        """
        在验证集上计算宏平均 F1。

        Returns
        -------
        float
            验证集宏平均 F1 值，值域 [0, 1]。
        """
        self.model.eval()
        all_preds: list[int] = []
        all_labels: list[int] = []

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels         = batch["label"].to(self.device)

                emotion_logits, _ = self.model(input_ids, attention_mask)
                preds = emotion_logits.argmax(dim=-1)

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        macro_f1: float = sklearn_f1(
            all_labels, all_preds, average="macro", zero_division=0
        )
        return macro_f1

    def _compute_loss(
        self,
        emotion_logits: torch.Tensor,
        lang_logits: torch.Tensor,
        labels: torch.Tensor,
        language_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算加权总损失。

        总损失 = emotion_loss_weight × CE(情感) + adversarial_loss_weight × CE(语言)

        Parameters
        ----------
        emotion_logits : torch.Tensor
            shape (B, 7)
        lang_logits : torch.Tensor
            shape (B, 2)
        labels : torch.Tensor
            情感标签，shape (B,)，值域 [0, 6]
        language_ids : torch.Tensor
            语言标签，shape (B,)，值域 {0, 1}

        Returns
        -------
        torch.Tensor
            标量损失值。
        """
        emotion_loss = self._emotion_criterion(emotion_logits, labels)
        lang_loss    = self._lang_criterion(lang_logits, language_ids)

        total_loss = (
            self.config.emotion_loss_weight * emotion_loss
            + self.config.adversarial_loss_weight * lang_loss
        )
        return total_loss

    # ------------------------------------------------------------------ #
    #  工具方法                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        """
        解析设备字符串为 torch.device。

        "auto" 时优先选择 CUDA GPU，否则回退到 CPU。
        """
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)
