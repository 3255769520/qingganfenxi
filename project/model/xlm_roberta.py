"""
model/xlm_roberta.py
--------------------
XLM-RoBERTa 跨语言细粒度情感分类模型。

模型结构：
    XLM-RoBERTa Encoder（xlm-roberta-base, ~278M 参数）
              │
           [CLS] 向量（768 维）
              ├──→ EmotionClassificationHead → emotion_logits (7 类)
              └──→ GradientReversalLayer(λ) → LanguageDiscriminator → lang_logits (2 类)

对抗学习原理：
    - 情感分类器最小化情感分类损失，学习情感相关特征
    - 语言判别器尝试区分中文/越南语
    - GRL 在反向传播时将梯度乘以 -λ，迫使编码器学习语言无关的情感特征
    - 最终编码器输出的 [CLS] 向量同时具备情感判别力和语言无关性
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# 延迟导入 transformers，兼容 4.x 和 5.x
_TRANSFORMERS_AVAILABLE = False
try:
    # transformers 5.x 中 XLMRobertaModel 依赖 Pillow>=9.1，
    # 若环境 Pillow 版本过低，回退到 AutoModel（功能等价）
    try:
        from transformers import XLMRobertaModel
    except (ImportError, ModuleNotFoundError):
        from transformers import AutoModel as XLMRobertaModel  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("transformers 未安装，XLMRobertaEmotionClassifier 将不可用。")


# ══════════════════════════════════════════════════════════════════════════════
#  梯度反转层（Gradient Reversal Layer, GRL）
# ══════════════════════════════════════════════════════════════════════════════

class GradientReversalFunction(torch.autograd.Function):
    """
    梯度反转自定义函数。

    - 前向传播：恒等变换（输出 = 输入）
    - 反向传播：梯度乘以 -lambda_，实现梯度反转
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                x: torch.Tensor,
                lambda_: float) -> torch.Tensor:
        ctx.save_for_backward(torch.tensor(lambda_))
        return x.clone()

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (lambda_,) = ctx.saved_tensors
        # 梯度反转：乘以 -lambda_
        return grad_output.neg() * lambda_.item(), None


class GradientReversalLayer(nn.Module):
    """
    梯度反转层（GRL）封装。

    Parameters
    ----------
    lambda_ : float
        梯度反转系数，默认 1.0。
        lambda_=0 时退化为恒等变换（梯度不反转）。
        训练过程中可动态调整以实现渐进式对抗训练。
    """

    def __init__(self, lambda_: float = 1.0) -> None:
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)

    def extra_repr(self) -> str:
        return f"lambda_={self.lambda_}"


# ══════════════════════════════════════════════════════════════════════════════
#  情感分类头
# ══════════════════════════════════════════════════════════════════════════════

class EmotionClassificationHead(nn.Module):
    """
    情感分类头：将 [CLS] 向量映射为 7 类情感 logits。

    结构：Linear(768, 256) → GELU → Dropout(0.1) → Linear(256, 7)

    Parameters
    ----------
    hidden_size : int
        编码器输出维度，XLM-RoBERTa-base 为 768。
    num_labels : int
        情感类别数，默认 7。
    dropout_prob : float
        Dropout 概率，默认 0.1。
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 7,
        dropout_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, 256)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(256, num_labels)

    def forward(self, cls_vector: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        cls_vector : torch.Tensor
            shape (B, hidden_size)

        Returns
        -------
        torch.Tensor
            shape (B, num_labels)，未经 softmax 的 logits
        """
        x = self.dense(cls_vector)
        x = self.activation(x)
        x = self.dropout(x)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════════════════════════
#  语言判别器
# ══════════════════════════════════════════════════════════════════════════════

class LanguageDiscriminator(nn.Module):
    """
    语言判别器：接收经过 GRL 的 [CLS] 向量，输出语言类别 logits。

    结构：Linear(768, 128) → GELU → Linear(128, 2)

    Parameters
    ----------
    hidden_size : int
        编码器输出维度，默认 768。
    """

    def __init__(self, hidden_size: int = 768) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, 128)
        self.activation = nn.GELU()
        self.classifier = nn.Linear(128, 2)  # 0=zh, 1=vi

    def forward(self, cls_vector: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        cls_vector : torch.Tensor
            经过 GRL 处理的 [CLS] 向量，shape (B, hidden_size)

        Returns
        -------
        torch.Tensor
            shape (B, 2)，未经 softmax 的语言类别 logits
        """
        x = self.dense(cls_vector)
        x = self.activation(x)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════════════════════════
#  完整分类模型
# ══════════════════════════════════════════════════════════════════════════════

class XLMRobertaEmotionClassifier(nn.Module):
    """
    基于 XLM-RoBERTa 的跨语言细粒度情感分类模型。

    集成编码器、情感分类头、GRL 和语言判别器，
    通过对抗训练实现中越双语语义对齐。

    Parameters
    ----------
    model_name : str
        HuggingFace 模型名称，默认 "xlm-roberta-base"。
    num_labels : int
        情感类别数，默认 7。
    lambda_ : float
        GRL 梯度反转系数，默认 1.0。

    使用示例::

        model = XLMRobertaEmotionClassifier()
        emotion_logits, lang_logits = model(input_ids, attention_mask)
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        num_labels: int = 7,
        lambda_: float = 1.0,
    ) -> None:
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers 未安装，请执行: pip install transformers"
            )
        super().__init__()
        self.model_name = model_name

        logger.info("正在加载预训练编码器: %s", model_name)
        self.encoder = XLMRobertaModel.from_pretrained(model_name)
        hidden_size: int = self.encoder.config.hidden_size  # 768

        self.emotion_head = EmotionClassificationHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
        )
        self.grl = GradientReversalLayer(lambda_=lambda_)
        self.lang_discriminator = LanguageDiscriminator(hidden_size=hidden_size)

        logger.info(
            "模型初始化完成，总参数量: %.1fM",
            sum(p.numel() for p in self.parameters()) / 1e6,
        )

    # ------------------------------------------------------------------ #
    #  前向传播                                                             #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。

        Parameters
        ----------
        input_ids : torch.Tensor
            shape (B, seq_len)
        attention_mask : torch.Tensor
            shape (B, seq_len)

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - emotion_logits : shape (B, 7)
            - lang_logits    : shape (B, 2)
        """
        # 编码器输出
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # 取 [CLS] 位置的向量（第 0 个 token）
        cls_vector: torch.Tensor = outputs.last_hidden_state[:, 0, :]  # (B, 768)

        # 情感分类分支
        emotion_logits = self.emotion_head(cls_vector)  # (B, 7)

        # 语言对抗分支：先经过 GRL，再送入判别器
        reversed_cls = self.grl(cls_vector)             # (B, 768)，梯度已反转
        lang_logits = self.lang_discriminator(reversed_cls)  # (B, 2)

        return emotion_logits, lang_logits

    # ------------------------------------------------------------------ #
    #  权重保存与加载                                                        #
    # ------------------------------------------------------------------ #

    def save_weights(self, path: str) -> None:
        """
        保存模型权重至指定路径。

        Parameters
        ----------
        path : str
            目标文件路径，父目录不存在时自动创建。
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info("模型权重已保存至: %s", path)

    def load_weights(self, path: str) -> None:
        """
        从指定路径加载模型权重。

        Parameters
        ----------
        path : str
            权重文件路径（.pt 文件）。

        Raises
        ------
        FileNotFoundError
            权重文件不存在时。
        RuntimeError
            权重格式与当前模型结构不匹配时（由 PyTorch 抛出）。
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"加载模型权重失败: path='{path}', 原因: 文件不存在"
            )
        state_dict = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict)
        logger.info("模型权重已从 '%s' 加载", path)
