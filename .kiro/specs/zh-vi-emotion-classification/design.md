# 技术设计文档：中越跨语言细粒度情感分类系统

## 概述

本系统基于 XLM-RoBERTa-base 预训练语言模型，构建支持中文与越南语双语的细粒度情感分类系统，识别 7 类情感标签（喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性）。系统通过梯度反转层（GRL）实现跨语言语义对齐，提升模型在两种语言上的泛化能力。

可视化前端（Streamlit）已完成，本设计文档聚焦于替换 mock 实现的四个核心模块：数据层（DataPipeline）、模型层（Model）、推理层（Predictor）、评估层（Evaluator）。

### 技术选型

| 组件 | 选型 | 理由 |
|------|------|------|
| 预训练模型 | `xlm-roberta-base` | 原生支持中越双语，参数量约 278M，适配 CPU |
| 深度学习框架 | PyTorch (CPU) | 生态成熟，transformers 库集成方便 |
| 分词器 | HuggingFace Tokenizers | 与 XLM-RoBERTa 配套，支持 SentencePiece |
| 中文分词 | jieba | 辅助中文文本清洗（非 tokenizer 必需） |
| 属性测试 | pytest + hypothesis | Python 生态标准 PBT 库 |

---

## 架构

### 系统架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit 可视化前端                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  单文本分析   │  │   批量分析   │  │      模型评估         │   │
│  │  pages/      │  │  pages/      │  │  pages/evaluation.py │   │
│  │  single.py   │  │  batch.py    │  │  (读取eval_results)  │   │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘   │
└─────────┼─────────────────┼───────────────────────┼─────────────┘
          │                 │                       │
          ▼                 ▼                       ▼
┌─────────────────────────────────────┐   ┌────────────────────┐
│         推理层 (Predictor)           │   │  评估结果 JSON      │
│   model/predictor.py                │   │  model/            │
│   - predict_single(text) -> dict    │   │  eval_results.json │
│   - predict_batch(texts) -> list    │   └────────────────────┘
│   - 单例模式加载模型                  │            ▲
└──────────────┬──────────────────────┘            │
               │                                   │
               ▼                                   │
┌─────────────────────────────────────┐   ┌────────────────────┐
│         模型层 (Model)               │   │  评估层 (Evaluator) │
│   model/xlm_roberta.py              │   │  model/evaluator.py│
│   ┌─────────────────────────────┐   │   │  scripts/          │
│   │  XLM-RoBERTa Encoder        │   │   │  evaluate.py       │
│   │  (xlm-roberta-base, 278M)   │   │   └────────────────────┘
│   └──────────────┬──────────────┘   │
│                  │ [CLS] vector      │
│         ┌────────┴────────┐         │
│         ▼                 ▼         │
│  ┌─────────────┐  ┌──────────────┐  │
│  │  分类头      │  │  GRL + 语言  │  │
│  │  (7类情感)   │  │  判别器      │  │
│  └─────────────┘  └──────────────┘  │
│   model/weights/best_model.pt       │
└─────────────────────────────────────┘
               ▲
               │
┌─────────────────────────────────────┐
│         数据层 (DataPipeline)        │
│   data/builder.py   (数据集构建)     │
│   data/preprocessor.py (预处理)     │
│   data/dataset.py   (Dataset类)     │
│   data/raw/         (原始CSV数据)   │
└─────────────────────────────────────┘
               ▲
               │
┌─────────────────────────────────────┐
│         训练层 (Trainer)             │
│   model/trainer.py                  │
│   scripts/train.py  (训练入口)       │
└─────────────────────────────────────┘
```

### 数据流说明

**训练流**：
```
data/raw/*.csv
  → data/builder.py (清洗、去重、分层划分)
  → data/preprocessor.py (XLM-RoBERTa tokenize, padding/truncation)
  → data/dataset.py (EmotionDataset, DataLoader)
  → model/trainer.py (前向传播, 损失计算, 反向传播)
  → model/weights/best_model.pt
```

**推理流**：
```
用户输入文本
  → model/predictor.py (单例加载 best_model.pt)
  → data/preprocessor.py (tokenize)
  → model/xlm_roberta.py (前向传播, 取情感 logits)
  → softmax → scores dict
  → 返回 {label, confidence, scores, language}
```

**评估流**：
```
data/raw/test.csv
  → model/evaluator.py (批量推理)
  → sklearn.metrics (precision, recall, f1, confusion_matrix)
  → model/eval_results.json
  → pages/evaluation.py (读取并可视化)
```

---

## 组件与接口

### 2.1 数据层

#### `data/builder.py` — DatasetBuilder

```python
class DatasetBuilder:
    """
    负责从原始数据源构建标准化数据集。
    支持从多个 CSV 文件合并、清洗、去重和分层划分。
    """

    def __init__(self, raw_dir: str = "data/raw") -> None: ...

    def load_raw(self, filename: str) -> pd.DataFrame:
        """
        加载单个原始 CSV 文件。
        文件需包含 text, label, language 三列。
        Raises:
            FileNotFoundError: 文件不存在时
            ValueError: 缺少必要列或标签不在 EMOTIONS 中时
        """

    def build(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        执行完整的数据集构建流程：
        1. 加载所有原始文件
        2. 合并、去重（按 text 字段）
        3. 分层划分（按 label + language 联合分层）
        返回: (train_df, val_df, test_df)
        """

    def statistics(self, df: pd.DataFrame) -> dict[str, dict[str, int]]:
        """
        输出数据统计报告。
        返回: {"zh": {"喜悦": 500, ...}, "vi": {...}}
        """

    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str = "data",
    ) -> None:
        """将三个划分保存为 train.csv, val.csv, test.csv"""
```

#### `data/preprocessor.py` — TextPreprocessor

```python
class TextPreprocessor:
    """
    基于 XLM-RoBERTa tokenizer 的文本预处理器。
    负责分词、编码、padding/truncation。
    """

    MAX_LENGTH: int = 128

    def __init__(self, model_name: str = "xlm-roberta-base") -> None:
        """初始化 tokenizer，首次运行会从 HuggingFace 下载"""

    def encode(
        self,
        text: str,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """
        对单条文本编码。
        返回包含 input_ids, attention_mask 的字典，shape 均为 (1, 128)。
        """

    def encode_batch(
        self,
        texts: list[str],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """
        批量编码，返回 shape (N, 128) 的张量字典。
        """

    def decode(self, input_ids: torch.Tensor) -> str:
        """
        将 input_ids 解码回文本（去除特殊标记）。
        用于验证 round-trip 属性。
        """
```

#### `data/dataset.py` — EmotionDataset

```python
LABEL2IDX: dict[str, int] = {
    "喜悦": 0, "愤怒": 1, "悲伤": 2,
    "惊讶": 3, "厌恶": 4, "恐惧": 5, "中性": 6,
}
IDX2LABEL: dict[int, str] = {v: k for k, v in LABEL2IDX.items()}

class EmotionDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset，封装情感分类数据。
    每条样本返回 input_ids, attention_mask, label, language_id。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessor: TextPreprocessor,
    ) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        返回:
            input_ids: shape (128,)
            attention_mask: shape (128,)
            label: scalar tensor, 值域 [0, 6]
            language_id: scalar tensor, 0=zh, 1=vi
        """
```

---

### 2.2 模型层

#### `model/xlm_roberta.py` — XLMRobertaEmotionClassifier

```python
class GradientReversalFunction(torch.autograd.Function):
    """梯度反转函数，前向传播恒等，反向传播乘以 -lambda"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor: ...

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]: ...


class GradientReversalLayer(nn.Module):
    """
    梯度反转层（GRL）。
    前向传播：恒等变换。
    反向传播：梯度乘以 -lambda，迫使编码器学习语言无关特征。
    """

    def __init__(self, lambda_: float = 1.0) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...


class EmotionClassificationHead(nn.Module):
    """
    情感分类头：Linear(768, 256) -> GELU -> Dropout(0.1) -> Linear(256, 7)
    """

    def __init__(self, hidden_size: int = 768, num_labels: int = 7) -> None: ...

    def forward(self, cls_vector: torch.Tensor) -> torch.Tensor:
        """输入: (B, 768)，输出: (B, 7) logits"""


class LanguageDiscriminator(nn.Module):
    """
    语言判别器：Linear(768, 128) -> GELU -> Linear(128, 2)
    接收经过 GRL 的 [CLS] 向量，输出语言类别 logits（0=zh, 1=vi）。
    """

    def __init__(self, hidden_size: int = 768) -> None: ...

    def forward(self, cls_vector: torch.Tensor) -> torch.Tensor:
        """输入: (B, 768)，输出: (B, 2) logits"""


class XLMRobertaEmotionClassifier(nn.Module):
    """
    完整的跨语言情感分类模型。

    结构：
        XLM-RoBERTa Encoder
              │
           [CLS] (768-dim)
              ├──→ EmotionClassificationHead → emotion_logits (7)
              └──→ GRL(λ) → LanguageDiscriminator → lang_logits (2)

    参数量：约 278M（XLM-RoBERTa-base）+ ~0.5M（分类头+判别器）
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        num_labels: int = 7,
        lambda_: float = 1.0,
    ) -> None: ...

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。
        返回: (emotion_logits, lang_logits)
            emotion_logits: shape (B, 7)
            lang_logits:    shape (B, 2)
        """

    def save_weights(self, path: str) -> None:
        """保存模型权重至指定路径"""

    def load_weights(self, path: str) -> None:
        """
        从指定路径加载权重。
        Raises:
            FileNotFoundError: 权重文件不存在时
            RuntimeError: 权重格式不匹配时
        """
```

---

### 2.3 训练层

#### `model/trainer.py` — Trainer

```python
@dataclass
class TrainerConfig:
    """训练超参数配置"""
    epochs: int = 10
    batch_size: int = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    emotion_loss_weight: float = 1.0
    adversarial_loss_weight: float = 0.1
    patience: int = 3                          # 早停耐心值
    save_path: str = "model/weights/best_model.pt"
    device: str = "auto"                       # "auto" | "cpu" | "cuda"


class Trainer:
    """
    端到端训练器。
    管理训练循环、验证、早停和模型保存。
    """

    def __init__(
        self,
        model: XLMRobertaEmotionClassifier,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> None: ...

    def train(self) -> TrainResult: ...

    def _train_epoch(self, epoch: int) -> float:
        """执行单个 epoch 训练，返回平均训练损失"""

    def _validate(self) -> float:
        """在验证集上计算宏平均 F1，返回 macro_f1"""

    def _compute_loss(
        self,
        emotion_logits: torch.Tensor,
        lang_logits: torch.Tensor,
        labels: torch.Tensor,
        language_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        总损失 = emotion_loss_weight * CE(emotion) +
                 adversarial_loss_weight * CE(language)
        """


@dataclass
class TrainResult:
    best_macro_f1: float
    best_epoch: int
    save_path: str
```

#### `scripts/train.py` — 训练入口

```python
# 命令行参数：
#   --epochs      训练轮数（默认 10）
#   --batch_size  批大小（默认 32）
#   --lr          学习率（默认 2e-5）
#   --save_path   模型保存路径（默认 model/weights/best_model.pt）
#   --data_dir    数据目录（默认 data/）
```

---

### 2.4 推理层

#### `model/predictor.py` — 推理接口（保持对外接口不变）

```python
# 对外接口（与现有 mock 完全兼容）
EMOTIONS: list[str]          # 7 类情感标签列表，顺序固定
EMOTION_COLORS: dict[str, str]  # 情感 → 颜色映射

def detect_language(text: str) -> str:
    """语言检测：含中文字符返回"中文"，否则返回"越南语" """

def predict_single(text: str) -> dict:
    """
    单文本推理。
    返回: {
        "label": str,           # 最高概率情感类别
        "confidence": float,    # 最高概率值
        "scores": dict[str, float],  # 所有类别概率，和为 1.0
        "language": str,        # "中文" 或 "越南语"
    }
    空白输入返回: label="中性", confidence=1.0, 其余 scores=0.0
    """

def predict_batch(texts: list[str]) -> list[dict]:
    """批量推理，返回与输入等长的结果列表"""


# 内部实现（不对外暴露）
class _ModelSingleton:
    """单例模式，确保模型只加载一次"""
    _instance: Optional[XLMRobertaEmotionClassifier] = None

    @classmethod
    def get(cls) -> Optional[XLMRobertaEmotionClassifier]:
        """
        首次调用时加载 best_model.pt。
        若文件不存在，记录 warning 并返回 None（触发 mock 回退）。
        """
```

---

### 2.5 评估层

#### `model/evaluator.py` — Evaluator

```python
class Evaluator:
    """
    在测试集上运行完整评估，生成结构化指标报告。
    """

    def __init__(
        self,
        predictor_fn: Callable[[list[str]], list[dict]],
        emotions: list[str] = EMOTIONS,
    ) -> None: ...

    def evaluate(
        self,
        test_df: pd.DataFrame,
    ) -> EvalResult:
        """
        对测试集执行推理并计算指标。
        test_df 需包含 text, label, language 三列。
        """

    def save(self, result: EvalResult, path: str = "model/eval_results.json") -> None:
        """将评估结果序列化为 JSON 并保存"""

    def load(self, path: str = "model/eval_results.json") -> EvalResult:
        """从 JSON 文件加载评估结果"""

    def print_summary(self, result: EvalResult) -> None:
        """输出宏平均 F1（中文）、宏平均 F1（越南语）、整体宏平均 F1 至控制台"""
```

---

## 数据模型

### 4.1 原始数据格式（CSV）

```
text,label,language
这个产品真的太棒了！,喜悦,zh
Sản phẩm này rất tốt!,喜悦,vi
```

字段约束：
- `text`：非空字符串
- `label`：必须是 EMOTIONS 列表中的一个值
- `language`：`zh` 或 `vi`

### 4.2 Dataset 样本格式

```python
{
    "input_ids":      torch.Tensor,  # shape (128,), dtype=torch.long
    "attention_mask": torch.Tensor,  # shape (128,), dtype=torch.long
    "label":          torch.Tensor,  # scalar, dtype=torch.long, 值域 [0,6]
    "language_id":    torch.Tensor,  # scalar, dtype=torch.long, 0=zh/1=vi
}
```

### 4.3 推理结果格式

```python
{
    "label":      str,              # e.g. "喜悦"
    "confidence": float,            # e.g. 0.8732
    "scores": {
        "喜悦": 0.8732,
        "愤怒": 0.0213,
        # ... 共 7 个键，值之和 = 1.0 (±1e-5)
    },
    "language":   str,              # "中文" 或 "越南语"
}
```

### 4.4 评估结果 JSON 格式规范

```json
{
  "zh": {
    "per_class": {
      "喜悦":  {"precision": 0.912, "recall": 0.887, "f1": 0.899},
      "愤怒":  {"precision": 0.876, "recall": 0.901, "f1": 0.888},
      "悲伤":  {"precision": 0.834, "recall": 0.856, "f1": 0.845},
      "惊讶":  {"precision": 0.798, "recall": 0.812, "f1": 0.805},
      "厌恶":  {"precision": 0.823, "recall": 0.798, "f1": 0.810},
      "恐惧":  {"precision": 0.867, "recall": 0.843, "f1": 0.855},
      "中性":  {"precision": 0.934, "recall": 0.921, "f1": 0.927}
    },
    "macro": {"precision": 0.863, "recall": 0.860, "f1": 0.861},
    "confusion_matrix": [[80,2,1,0,1,0,2], ...]
  },
  "vi": {
    "per_class": { ... },
    "macro": { ... },
    "confusion_matrix": [...]
  },
  "overall_macro_f1": 0.855,
  "generated_at": "2024-01-15T10:30:00"
}
```

### 4.5 EvalResult 数据类

```python
@dataclass
class PerClassMetrics:
    precision: float
    recall: float
    f1: float

@dataclass
class LangEvalResult:
    per_class: dict[str, PerClassMetrics]   # 键为情感类别名
    macro: PerClassMetrics
    confusion_matrix: list[list[int]]        # 7×7

@dataclass
class EvalResult:
    zh: LangEvalResult
    vi: LangEvalResult
    overall_macro_f1: float
    generated_at: str                        # ISO 8601 时间戳
```

### 4.6 TrainerConfig 与 TrainResult

见 2.3 节。

---


## 正确性属性

*属性（Property）是在系统所有合法执行路径上都应成立的特征或行为——本质上是对系统应做什么的形式化陈述。属性是人类可读规范与机器可验证正确性保证之间的桥梁。*

### 属性 1：数据集覆盖所有语言与情感类别，且每类样本数满足下界

*对于任意* 由 DatasetBuilder 构建的数据集，中文和越南语各自应包含全部 7 类情感标签，且每种语言每个情感类别的样本数量不少于 400 条。

**验证：需求 1.1、1.3**

---

### 属性 2：分层划分保持类别比例

*对于任意* 数据集，执行 70/15/15 分层划分后，训练集、验证集、测试集中各情感类别的样本比例应与总体数据集中的比例近似一致（误差在 ±5% 以内）。

**验证：需求 1.4**

---

### 属性 3：同一划分内无重复文本

*对于任意* 经过 DatasetBuilder 处理的数据集，训练集、验证集、测试集各自内部不应存在完全相同的 text 字段值。

**验证：需求 1.8**

---

### 属性 4：统计报告覆盖所有语言和类别

*对于任意* 包含中越双语数据的 DataFrame，`statistics()` 函数应返回包含 `zh` 和 `vi` 两个键的字典，且每个键下包含全部 7 个情感类别的计数。

**验证：需求 1.7**

---

### 属性 5：编码后序列长度恒为 128

*对于任意* 文本（无论长短），`TextPreprocessor.encode()` 返回的 `input_ids` 和 `attention_mask` 的长度均应恰好为 128；短文本的 `attention_mask` 中填充位置值为 0，非填充位置值为 1。

**验证：需求 2.2、2.3**

---

### 属性 6：Dataset 索引访问返回正确结构

*对于任意* `EmotionDataset` 实例和任意合法索引，`__getitem__` 应返回包含 `input_ids`（shape 128）、`attention_mask`（shape 128）、`label`（值域 [0,6]）、`language_id`（值域 {0,1}）四个字段的字典。

**验证：需求 2.5**

---

### 属性 7：编码-解码 Round-Trip

*对于任意* 非空文本，经过 `TextPreprocessor.encode()` 编码后再通过 `decode()` 解码，去除特殊标记后的结果应与原始文本在语义上等价（字符串相等或仅有空白差异）。

**验证：需求 2.6**

---

### 属性 8：模型前向传播输出形状正确

*对于任意* 批大小 B 的输入（`input_ids` shape (B, 128)），`XLMRobertaEmotionClassifier.forward()` 应同时返回 shape 为 (B, 7) 的 `emotion_logits` 和 shape 为 (B, 2) 的 `lang_logits`。

**验证：需求 3.2、3.3、3.4**

---

### 属性 9：总损失等于加权和

*对于任意* 情感损失值和对抗损失值，Trainer 计算的总损失应等于 `emotion_loss_weight * emotion_loss + adversarial_loss_weight * adversarial_loss`（在浮点精度 1e-6 范围内）。

**验证：需求 4.1**

---

### 属性 10：predict_single 返回结构完整

*对于任意* 非空文本，`predict_single()` 应返回包含 `label`（str，属于 EMOTIONS）、`confidence`（float，值域 [0,1]）、`scores`（dict，包含全部 7 个情感类别键）、`language`（str，为"中文"或"越南语"）四个字段的字典。

**验证：需求 5.1**

---

### 属性 11：predict_batch 长度不变性

*对于任意* 长度为 N 的文本列表，`predict_batch()` 应返回恰好包含 N 个字典的列表。

**验证：需求 5.2、5.8**

---

### 属性 12：scores 概率归一化

*对于任意* 输入文本，`predict_single()` 返回的 `scores` 字典中所有值之和应等于 1.0（在浮点精度 1e-5 范围内）。

**验证：需求 5.6**

---

### 属性 13：评估 F1 等于调和平均数

*对于任意* 情感类别，Evaluator 计算的 F1 值应等于对应精确率和召回率的调和平均数：`F1 = 2 * P * R / (P + R)`（在浮点精度 1e-6 范围内）。

**验证：需求 6.6**

---

### 属性 14：评估结果 JSON Round-Trip

*对于任意* `EvalResult` 实例，经过 `Evaluator.save()` 序列化为 JSON 后再通过 `Evaluator.load()` 反序列化，应得到与原始实例字段值完全相同的对象。

**验证：需求 6.4**

---

### 属性 15：混淆矩阵形状为 7×7

*对于任意* 测试集，Evaluator 为中文和越南语各生成的混淆矩阵应为 7 行 7 列的二维列表，且行列顺序与 EMOTIONS 列表一致。

**验证：需求 6.3**

---

## 错误处理

### 错误处理约定

系统采用以下统一的错误处理策略：

**1. 异常层级**

```
SystemError（基类）
├── DataPipelineError
│   ├── FileNotFoundError（文件不存在）
│   └── DataFormatError（格式不符合预期）
├── ModelError
│   ├── WeightLoadError（权重加载失败）
│   └── InferenceError（推理过程异常）
└── EvaluationError
    └── ResultSerializationError（序列化/反序列化失败）
```

**2. 异常消息格式**

所有异常消息应包含：操作名称、相关路径或参数、失败原因。

```python
# 示例
raise DataFormatError(
    f"加载数据文件失败: path='{path}', "
    f"原因: 缺少必要列 {missing_cols}"
)
```

**3. 推理层回退策略**

Predictor 采用"降级不崩溃"原则：
- 权重文件不存在 → `logging.warning` + 回退 mock 推理
- 推理过程异常 → `logging.error` + 返回中性标签（confidence=1.0）

**4. 训练层 NaN 检测**

```python
if torch.isnan(loss):
    logger.error(f"NaN 损失: epoch={epoch}, batch={batch_idx}")
    raise TrainingError(f"NaN loss at epoch {epoch}, batch {batch_idx}")
```

**5. 日志规范**

使用 Python 标准 `logging` 模块，格式：
```
%(asctime)s [%(levelname)s] %(name)s: %(message)s
```

---

## 测试策略

### 双轨测试方法

本系统采用单元测试与属性测试相结合的双轨策略，两者互补：

- **单元测试**：验证具体示例、边界情况和错误处理
- **属性测试**：通过随机生成大量输入验证通用属性

### 属性测试配置

- 属性测试库：`hypothesis`（Python 生态标准 PBT 库）
- 每个属性测试最少运行 **100 次**迭代（通过 `@settings(max_examples=100)` 配置）
- 每个属性测试必须通过注释引用设计文档中的属性编号
- 标签格式：`# Feature: zh-vi-emotion-classification, Property {N}: {属性描述}`

### 属性测试实现要求

每个正确性属性对应**一个**属性测试函数：

```python
from hypothesis import given, settings, strategies as st

# Feature: zh-vi-emotion-classification, Property 12: scores 概率归一化
@given(text=st.text(min_size=1))
@settings(max_examples=100)
def test_scores_sum_to_one(text):
    result = predict_single(text)
    assert abs(sum(result["scores"].values()) - 1.0) < 1e-5
```

### 属性测试覆盖矩阵

| 属性编号 | 测试函数名 | 生成策略 |
|---------|-----------|---------|
| 属性 1 | `test_dataset_coverage` | 随机生成多语言多类别数据 |
| 属性 2 | `test_stratified_split_ratio` | 随机生成不均衡数据集 |
| 属性 3 | `test_no_duplicate_in_split` | 随机生成含重复文本的数据 |
| 属性 4 | `test_statistics_coverage` | 随机生成双语数据 |
| 属性 5 | `test_encoding_length_always_128` | 随机生成各种长度的文本 |
| 属性 6 | `test_dataset_item_structure` | 随机索引访问 |
| 属性 7 | `test_encode_decode_roundtrip` | 随机生成中越文本 |
| 属性 8 | `test_model_output_shape` | 随机批大小 B ∈ [1, 16] |
| 属性 9 | `test_loss_weighted_sum` | 随机损失权重和损失值 |
| 属性 10 | `test_predict_single_structure` | 随机中越文本 |
| 属性 11 | `test_predict_batch_length_invariant` | 随机长度列表 |
| 属性 12 | `test_scores_sum_to_one` | 随机文本 |
| 属性 13 | `test_f1_harmonic_mean` | 随机 P/R 值对 |
| 属性 14 | `test_eval_result_roundtrip` | 随机 EvalResult 实例 |
| 属性 15 | `test_confusion_matrix_shape` | 随机测试集 |

### 单元测试覆盖要点

**边界情况（edge cases）**：
- 空字符串/纯空白输入 → 返回中性标签（需求 5.5）
- 权重文件不存在 → 回退 mock（需求 5.7）
- 文件不存在/格式错误 → 抛出含路径的异常（需求 1.6）
- NaN 损失 → 终止训练并记录（需求 4.7）
- 模型权重加载失败 → 抛出含路径的异常（需求 3.8）
- eval_results.json 不存在 → 前端回退 mock（需求 6.5）

**具体示例（examples）**：
- 数据集总量满足 3500 条下界（需求 1.2）
- CSV 输出包含正确的三列（需求 1.5）
- LABEL2IDX 与 EMOTIONS 顺序一致（需求 2.4）
- EMOTIONS 和 EMOTION_COLORS 接口不变（需求 5.4）
- 模型参数量不超过 280M（需求 3.6）
- GRL lambda=0 时梯度不反转（需求 3.5）
- 早停在连续 3 个 epoch 未提升时触发（需求 4.4）
- TrainResult 包含三个必要字段（需求 4.6）
- 设备自动选择逻辑（需求 4.9）

### 测试目录结构

```
project/
└── tests/
    ├── test_data_builder.py      # 属性 1-4，边界 1.6
    ├── test_preprocessor.py      # 属性 5-7，示例 2.4
    ├── test_model.py             # 属性 8，示例 3.5、3.6，边界 3.8
    ├── test_trainer.py           # 属性 9，示例 4.4、4.5、4.6、4.9，边界 4.7
    ├── test_predictor.py         # 属性 10-12，示例 5.4，边界 5.5、5.7
    └── test_evaluator.py         # 属性 13-15，边界 6.5
```
