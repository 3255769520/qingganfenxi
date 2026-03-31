# 中越跨语言细粒度情感分类系统 — 技术文档

> 版本：1.0 | 语言：中文 | 项目类型：大学生创新训练项目
> 最后更新：2026-03-31

---

## 目录

1. [项目简介](#一项目简介)
2. [系统架构](#二系统架构)
3. [目录结构](#三目录结构)
4. [环境配置](#四环境配置)
5. [数据集构建](#五数据集构建)
6. [模型结构](#六模型结构)
7. [训练流程](#七训练流程)
8. [推理接口](#八推理接口)
9. [评估方法](#九评估方法)
10. [可视化系统](#十可视化系统)
11. [完整运行流程](#十一完整运行流程)
12. [常见问题](#十二常见问题)
13. [代码规范](#十三代码规范)

---

## 一、项目简介

本项目面向中文与越南语双语场景，基于 XLM-RoBERTa-base 预训练语言模型，
构建跨语言细粒度情感分类系统，支持识别 7 类情感标签：

| 标签 | 说明 |
|------|------|
| 喜悦 | 高兴、满足、幸福等正向情绪 |
| 愤怒 | 生气、愤慨、不满等负向情绪 |
| 悲伤 | 难过、伤心、失落等负向情绪 |
| 惊讶 | 意外、震惊、不可思议等情绪 |
| 厌恶 | 反感、恶心、排斥等负向情绪 |
| 恐惧 | 害怕、恐慌、不安等负向情绪 |
| 中性 | 无明显情感倾向的陈述性文本 |

**核心创新点：**
- 通过梯度反转层（GRL）实现中越双语语义对齐，解决低资源越南语迁移问题
- 轻量化设计，适配普通 CPU 环境运行
- 配套 Streamlit 可视化系统，支持单文本分析、批量分析、模型评估三大功能

---

## 二、系统架构

### 2.1 整体架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                      Streamlit 可视化前端                          │
│  ┌─────────────┐   ┌─────────────┐   ┌──────────────────────┐   │
│  │  单文本分析  │   │   批量分析   │   │      模型评估         │   │
│  │ pages/      │   │ pages/      │   │ pages/evaluation.py  │   │
│  │ single.py   │   │ batch.py    │   │ (读取eval_results)   │   │
│  └──────┬──────┘   └──────┬──────┘   └──────────┬───────────┘   │
└─────────┼────────────────┼────────────────────────┼──────────────┘
          │                │                        │
          ▼                ▼                        ▼
┌──────────────────────────────────┐    ┌─────────────────────┐
│        推理层 (Predictor)         │    │   评估结果 JSON      │
│  model/predictor.py              │    │ model/              │
│  · predict_single(text) -> dict  │    │ eval_results.json   │
│  · predict_batch(texts) -> list  │    └─────────────────────┘
│  · 单例模式，权重不存在自动回退    │              ▲
└──────────────┬───────────────────┘              │
               │                                  │
               ▼                                  │
┌──────────────────────────────────┐    ┌─────────────────────┐
│        模型层 (Model)             │    │   评估层 (Evaluator) │
│  model/xlm_roberta.py            │    │ model/evaluator.py  │
│                                  │    │ scripts/evaluate.py │
│  XLM-RoBERTa Encoder (~278M)     │    └─────────────────────┘
│         │ [CLS] 768维             │
│    ┌────┴────┐                   │
│    ▼         ▼                   │
│  情感分类头  GRL(λ)+语言判别器    │
│  (7类情感)  (中文/越南语)         │
│                                  │
│  model/weights/best_model.pt     │
└──────────────┬───────────────────┘
               ▲
               │
┌──────────────────────────────────┐
│        数据层 (DataPipeline)      │
│  data/builder.py    数据集构建    │
│  data/preprocessor.py  文本编码  │
│  data/dataset.py    Dataset封装  │
│  data/raw/          原始CSV数据  │
└──────────────┬───────────────────┘
               ▲
               │
┌──────────────────────────────────┐
│        训练层 (Trainer)           │
│  model/trainer.py                │
│  scripts/train.py   训练入口     │
└──────────────────────────────────┘
```

### 2.2 数据流说明

**训练流：**
```
data/raw/*.csv
  → DatasetBuilder（清洗、去重、分层划分）
  → TextPreprocessor（XLM-RoBERTa tokenize，padding/truncation）
  → EmotionDataset（PyTorch Dataset，DataLoader）
  → Trainer（前向传播、损失计算、反向传播、早停）
  → model/weights/best_model.pt
```

**推理流：**
```
用户输入文本
  → predictor.py（单例加载 best_model.pt）
  → TextPreprocessor（tokenize）
  → XLMRobertaEmotionClassifier（前向传播，取情感 logits）
  → softmax → scores dict
  → 返回 {label, confidence, scores, language}
```

**评估流：**
```
data/test.csv
  → Evaluator（批量推理）
  → sklearn.metrics（precision, recall, f1, confusion_matrix）
  → model/eval_results.json
  → pages/evaluation.py（读取并可视化）
```

### 2.3 技术选型

| 组件 | 选型 | 版本要求 | 理由 |
|------|------|---------|------|
| 预训练模型 | `xlm-roberta-base` | - | 原生支持中越双语，~278M 参数，适配 CPU |
| 深度学习框架 | PyTorch | ≥2.1.0 | 生态成熟，transformers 集成方便 |
| 预训练模型库 | transformers | ≥4.38.0 | HuggingFace 官方库，提供 tokenizer 和模型 |
| 可视化框架 | Streamlit | ≥1.32.0 | 轻量级，适合快速搭建交互式界面 |
| 评估工具 | scikit-learn | ≥1.3.0 | 提供精确率/召回率/F1/混淆矩阵计算 |
| 数据处理 | pandas | ≥2.0.0 | CSV 读写、数据划分 |
| 图表库 | plotly | ≥5.18.0 | 交互式图表，与 Streamlit 集成良好 |

---

## 三、目录结构

```
project/
├── app.py                        # Streamlit 应用入口，侧边栏导航
├── requirements.txt              # Python 依赖列表
├── sample_data.csv               # 示例数据（12条中越双语样本）
├── 启动教程.md                    # 快速启动说明
│
├── data/                         # 数据层
│   ├── __init__.py
│   ├── builder.py                # DatasetBuilder：加载、清洗、分层划分
│   ├── preprocessor.py           # TextPreprocessor：XLM-RoBERTa tokenize
│   ├── dataset.py                # EmotionDataset：PyTorch Dataset 封装
│   ├── train.csv                 # 训练集（约 4899 条，70%）
│   ├── val.csv                   # 验证集（约 1050 条，15%）
│   ├── test.csv                  # 测试集（约 1050 条，15%）
│   └── raw/
│       ├── generate_seed_data.py # 数据集生成脚本（种子句+模板扩充）
│       ├── zh_emotions.csv       # 中文原始数据（3500 条，每类 500 条）
│       └── vi_emotions.csv       # 越南语原始数据（3500 条，每类 500 条）
│
├── model/                        # 模型层
│   ├── __init__.py
│   ├── xlm_roberta.py            # 模型定义：编码器 + 分类头 + GRL + 判别器
│   ├── trainer.py                # Trainer：训练循环、早停、NaN 检测
│   ├── predictor.py              # 推理接口：单例模式，权重不存在自动回退 mock
│   ├── evaluator.py              # Evaluator：测试集评估，输出 JSON
│   ├── eval_results.json         # 评估结果（运行 evaluate.py 后生成）
│   └── weights/
│       └── best_model.pt         # 最优模型权重（训练后生成，不上传 git）
│
├── pages/                        # Streamlit 页面
│   ├── single.py                 # 单文本分析页：语言检测 + 情感结果 + 置信度图
│   ├── batch.py                  # 批量分析页：CSV 上传 + 分布饼图 + 对比柱状图
│   └── evaluation.py             # 模型评估页：自动读取真实结果，回退 mock
│
├── scripts/                      # 命令行脚本
│   ├── __init__.py
│   ├── train.py                  # 训练入口：argparse 参数 + 完整训练流
│   └── evaluate.py               # 评估入口：argparse 参数 + 完整评估流
│
└── docs/
    └── technical_report.md       # 本技术文档
```

---

## 四、环境配置

### 4.1 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Linux / macOS / Windows |
| Python | 3.8 及以上（推荐 3.10） |
| 内存 | ≥8GB（CPU 推理），≥16GB（训练） |
| 磁盘 | ≥5GB（模型权重约 1.1GB） |
| GPU | 可选，有 CUDA GPU 时训练速度显著提升 |

### 4.2 安装依赖

```bash
# 进入项目目录
cd project

# 安装所有依赖
pip install -r requirements.txt

# 若需要 CPU 版 PyTorch（避免下载 GPU 版占用额外空间）
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 4.3 下载预训练模型（重要）

由于 HuggingFace 在部分网络环境下无法直接访问，推荐使用国内镜像：

**方法一：使用 hf-mirror.com（推荐）**

```bash
# 设置环境变量，所有 from_pretrained 调用自动走镜像
export HF_ENDPOINT=https://hf-mirror.com

# 然后正常运行训练脚本，首次运行会自动下载模型
python3 scripts/train.py --epochs 1 --batch_size 16
```

**方法二：手动下载后离线使用**

```bash
# 安装 huggingface_hub 下载工具
pip install huggingface_hub

# 使用镜像下载 xlm-roberta-base 到本地
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='xlm-roberta-base',
    local_dir='./xlm-roberta-base',
    endpoint='https://hf-mirror.com'
)
print('下载完成')
"

# 修改训练脚本的 --model_name 参数指向本地路径
python3 scripts/train.py --model_name ./xlm-roberta-base --epochs 5
```

**方法三：使用 ModelScope（阿里云）**

```bash
pip install modelscope

python3 -c "
from modelscope import snapshot_download
model_dir = snapshot_download('damo/nlp_roberta_backbone_base_std', cache_dir='./modelscope_cache')
print('下载路径:', model_dir)
"
```

---

## 五、数据集构建

### 5.1 数据来源与规模

本项目采用**内置种子句 + 模板扩充**的方式构建数据集，无需外部数据源：

| 语言 | 原始条数 | 每类条数 | 来源 |
|------|---------|---------|------|
| 中文 | 3500 | 500 | 人工编写种子句 + 前缀/后缀模板扩充 |
| 越南语 | 3500 | 500 | 人工编写种子句 + 连接词变体扩充 |
| **合计** | **7000** | **1000** | - |

种子句覆盖场景：跨境电商评论、社交媒体留言、日常对话、新闻短评、文旅反馈。

### 5.2 数据格式

原始 CSV 文件（`data/raw/zh_emotions.csv`、`data/raw/vi_emotions.csv`）格式：

```csv
text,label,language
这个产品真的太棒了，用了之后非常满意！,喜悦,zh
Sản phẩm này thật tuyệt vời tôi rất hài lòng!,喜悦,vi
快递慢得要死，客服态度还很差，气死我了。,愤怒,zh
```

| 字段 | 类型 | 合法值 |
|------|------|--------|
| `text` | str | 非空字符串 |
| `label` | str | 喜悦/愤怒/悲伤/惊讶/厌恶/恐惧/中性 |
| `language` | str | `zh`（中文）或 `vi`（越南语） |

### 5.3 数据集划分统计

采用**分层划分**（Stratified Split），按 `label + language` 联合分层，
保证每个划分中各类别比例与总体一致，随机种子固定为 42。

| 情感类别 | 中文原始 | 越南语原始 | 训练集 | 验证集 | 测试集 |
|---------|---------|----------|--------|--------|--------|
| 喜悦 | 500 | 500 | ~700 | ~150 | ~150 |
| 愤怒 | 500 | 500 | ~700 | ~150 | ~150 |
| 悲伤 | 500 | 500 | ~700 | ~150 | ~150 |
| 惊讶 | 500 | 500 | ~700 | ~150 | ~150 |
| 厌恶 | 500 | 500 | ~700 | ~150 | ~150 |
| 恐惧 | 500 | 500 | ~700 | ~150 | ~150 |
| 中性 | 500 | 500 | ~699 | ~150 | ~150 |
| **合计** | **3500** | **3500** | **4899** | **1050** | **1050** |

### 5.4 预处理流程

```
原始文本
  │
  ▼
XLMRobertaTokenizerFast.from_pretrained("xlm-roberta-base")
  │  · 自动处理中文/越南语分词（SentencePiece）
  │  · 截断：超过 128 token 时截断，保留 [CLS] 和 [SEP]
  │  · 填充：不足 128 token 时用 [PAD] 填充，attention_mask=0
  │
  ▼
input_ids:      shape (128,)  dtype=torch.long
attention_mask: shape (128,)  dtype=torch.long  (1=有效, 0=填充)
label:          scalar        dtype=torch.long  (0~6)
language_id:    scalar        dtype=torch.long  (0=zh, 1=vi)
```

**标签映射表：**

| 情感 | 索引 | 情感 | 索引 |
|------|------|------|------|
| 喜悦 | 0 | 厌恶 | 4 |
| 愤怒 | 1 | 恐惧 | 5 |
| 悲伤 | 2 | 中性 | 6 |
| 惊讶 | 3 | | |

### 5.5 生成数据集

```bash
# 从 project/ 目录运行
python3 data/raw/generate_seed_data.py
```

输出：
- `data/raw/zh_emotions.csv`（3500 条中文数据）
- `data/raw/vi_emotions.csv`（3500 条越南语数据）

### 5.6 构建训练/验证/测试集

```bash
python3 -c "
import sys; sys.path.insert(0, '.')
from data.builder import DatasetBuilder
builder = DatasetBuilder(raw_dir='data/raw')
train_df, val_df, test_df = builder.build()
builder.save_splits(train_df, val_df, test_df, output_dir='data')
stats = builder.statistics(train_df)
import json; print(json.dumps(stats, ensure_ascii=False, indent=2))
"
```

---

## 六、模型结构

### 6.1 整体结构图

```
输入文本（中文或越南语）
    │
    ▼  XLMRobertaTokenizerFast
input_ids + attention_mask  shape: (B, 128)
    │
    ▼  XLM-RoBERTa Encoder（xlm-roberta-base）
last_hidden_state  shape: (B, 128, 768)
    │
    ▼  取第 0 个 token（[CLS] 位置）
cls_vector  shape: (B, 768)
    │
    ├─────────────────────────────────────────┐
    │                                         │
    ▼  EmotionClassificationHead              ▼  GradientReversalLayer(λ)
Linear(768→256)                          cls_vector（梯度已反转）
→ GELU                                        │
→ Dropout(0.1)                               ▼  LanguageDiscriminator
→ Linear(256→7)                         Linear(768→128)
    │                                    → GELU
    ▼                                    → Linear(128→2)
emotion_logits  shape: (B, 7)                │
    │                                        ▼
    ▼  softmax                          lang_logits  shape: (B, 2)
情感概率分布（和为 1.0）                  （0=中文, 1=越南语）
```

### 6.2 各子模块说明

**XLM-RoBERTa Encoder**
- 基于 `xlm-roberta-base`，支持 100 种语言，原生支持中文和越南语
- 参数量约 278M，12 层 Transformer，隐藏层维度 768
- 输出 `last_hidden_state`，取 `[CLS]` 位置向量作为句子级表示

**EmotionClassificationHead（情感分类头）**
```
Linear(768 → 256) → GELU → Dropout(0.1) → Linear(256 → 7)
```
- 两层全连接网络，中间加 GELU 激活和 Dropout 防止过拟合
- 输出 7 维 logits，经 softmax 得到各情感类别概率

**GradientReversalLayer（梯度反转层，GRL）**
- 前向传播：恒等变换（输出 = 输入）
- 反向传播：梯度乘以 `-λ`（默认 λ=1.0）
- 作用：迫使编码器学习语言无关的情感特征，实现跨语言对齐

**LanguageDiscriminator（语言判别器）**
```
Linear(768 → 128) → GELU → Linear(128 → 2)
```
- 接收经过 GRL 的 [CLS] 向量，尝试区分中文/越南语
- 与 GRL 配合形成对抗训练：判别器越准确，编码器越被迫消除语言差异

### 6.3 对抗训练原理

```
编码器目标：
  最小化情感分类损失（学习情感特征）
  + 通过 GRL 最大化语言判别损失（消除语言差异）

语言判别器目标：
  最小化语言判别损失（区分中文/越南语）

博弈结果：
  编码器输出的 [CLS] 向量同时具备：
  ✓ 情感判别力（能区分 7 类情感）
  ✓ 语言无关性（无法区分中文/越南语）
```

### 6.4 模型参数量

| 组件 | 参数量 | 占比 |
|------|--------|------|
| XLM-RoBERTa Encoder | ~278.0M | 99.8% |
| EmotionClassificationHead | ~0.46M | 0.17% |
| LanguageDiscriminator | ~0.10M | 0.04% |
| **总计** | **~278.6M** | 100% |

---

## 七、训练流程

### 7.1 训练脚本使用

```bash
# 从 project/ 目录运行

# 默认参数（10 epochs，batch_size=32）
python3 scripts/train.py

# 推荐参数（CPU 环境，速度与效果平衡）
python3 scripts/train.py --epochs 5 --batch_size 16 --lr 2e-5

# 使用国内镜像下载模型（网络受限时）
HF_ENDPOINT=https://hf-mirror.com python3 scripts/train.py --epochs 5 --batch_size 16

# 查看所有可用参数
python3 scripts/train.py --help
```

**所有命令行参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 10 | 最大训练轮数 |
| `--batch_size` | 32 | 批大小（CPU 建议 16） |
| `--lr` | 2e-5 | AdamW 学习率 |
| `--weight_decay` | 0.01 | AdamW 权重衰减 |
| `--emotion_loss_weight` | 1.0 | 情感分类损失权重 |
| `--adversarial_loss_weight` | 0.1 | 语言对抗损失权重 |
| `--patience` | 3 | 早停耐心值 |
| `--save_path` | `model/weights/best_model.pt` | 权重保存路径 |
| `--data_dir` | `data` | 数据目录 |
| `--model_name` | `xlm-roberta-base` | 预训练模型名称或本地路径 |
| `--device` | `auto` | 设备（auto/cpu/cuda） |

### 7.2 损失函数

```
总损失 = emotion_loss_weight × CrossEntropy(情感分类)
       + adversarial_loss_weight × CrossEntropy(语言判别)
       = 1.0 × CE(emotion) + 0.1 × CE(language)
```

情感分类损失权重（1.0）远大于对抗损失权重（0.1），确保模型主要优化情感分类，
对抗训练作为辅助约束实现语言对齐。

### 7.3 优化器配置

- **优化器**：AdamW（Adam + 权重衰减，防止过拟合）
- **学习率**：2e-5（微调预训练模型的标准学习率）
- **权重衰减**：0.01
- **梯度裁剪**：max_norm=1.0（防止梯度爆炸）

### 7.4 早停策略

验证集宏平均 F1 连续 `patience=3` 个 epoch 未提升时终止训练，
自动保存历史最优权重至 `model/weights/best_model.pt`。

```
Epoch 1: val_macro_f1=0.6234  ✓ 新最优，保存权重
Epoch 2: val_macro_f1=0.6891  ✓ 新最优，保存权重
Epoch 3: val_macro_f1=0.7123  ✓ 新最优，保存权重
Epoch 4: val_macro_f1=0.7098  ✗ 未提升（1/3）
Epoch 5: val_macro_f1=0.7056  ✗ 未提升（2/3）
Epoch 6: val_macro_f1=0.7034  ✗ 未提升（3/3）→ 早停触发
```

### 7.5 设备自动选择

```python
device = "auto"  # 优先 CUDA GPU，不可用时回退 CPU
```

训练结束后输出摘要：
```
============================================================
训练完成
  最优验证集宏平均 F1 : 0.7123
  最优 epoch          : 3
  模型保存路径        : model/weights/best_model.pt
============================================================
```

### 7.6 NaN 损失保护

训练过程中若出现 NaN 损失（通常由学习率过大或数据异常导致），
系统自动记录 epoch/batch 编号并终止训练，避免无效训练继续消耗资源。

```
建议：若出现 NaN，尝试降低学习率（--lr 1e-5）或减小批大小（--batch_size 8）
```

---

## 八、推理接口

### 8.1 接口说明

推理接口位于 `model/predictor.py`，对外暴露三个函数和两个常量，
与原 mock 版本完全兼容，可视化页面无需修改。

```python
# 情感类别列表（顺序固定，与模型输出索引对应）
EMOTIONS: list[str] = ["喜悦", "愤怒", "悲伤", "惊讶", "厌恶", "恐惧", "中性"]

# 情感 → 颜色映射（用于可视化）
EMOTION_COLORS: dict[str, str] = { "喜悦": "#FFD700", ... }

def detect_language(text: str) -> str:
    """语言检测：含中文字符返回'中文'，否则返回'越南语'"""

def predict_single(text: str) -> dict:
    """
    单文本推理。
    返回: {
        "label":      str,              # 最高概率情感类别，如 "喜悦"
        "confidence": float,            # 最高概率值，如 0.8732
        "scores":     dict[str, float], # 所有类别概率，和为 1.0
        "language":   str,              # "中文" 或 "越南语"
    }
    """

def predict_batch(texts: list[str]) -> list[dict]:
    """批量推理，返回与输入等长的结果列表"""
```

### 8.2 单例模式

模型只在首次调用时加载，后续调用复用已加载实例，避免重复加载开销：

```
首次调用 predict_single() 或 predict_batch()
  │
  ▼ _ModelSingleton.get()
  ├── 检查 model/weights/best_model.pt 是否存在
  │     ├── 存在 → 加载模型权重，缓存实例
  │     └── 不存在 → logging.warning + 返回 None（触发 mock 回退）
  │
  ▼ 后续调用
  └── 直接复用缓存实例，无需重新加载
```

### 8.3 降级策略

权重文件不存在时，系统自动回退至 mock 随机推理，保证前端页面不崩溃：

```
model/weights/best_model.pt 不存在
  → 控制台输出 WARNING 提示
  → predict_single/predict_batch 使用随机数模拟推理
  → 前端页面正常显示（结果为随机，仅供界面演示）
```

### 8.4 特殊输入处理

| 输入类型 | 处理方式 |
|---------|---------|
| 空字符串 `""` | 直接返回 label="中性", confidence=1.0 |
| 纯空白 `"   "` | 直接返回 label="中性", confidence=1.0 |
| 正常文本 | 经模型推理返回真实结果 |
| 混合中越文本 | 按中文字符占比判断语言 |

---

## 九、评估方法

### 9.1 评估脚本使用

```bash
# 从 project/ 目录运行

# 默认参数（测试集路径 data/test.csv，结果保存至 model/eval_results.json）
python3 scripts/evaluate.py

# 自定义参数
python3 scripts/evaluate.py --test_csv data/test.csv --output model/eval_results.json
```

### 9.2 评估指标

对中文和越南语分别计算：

| 指标 | 说明 | 计算方式 |
|------|------|---------|
| 精确率（Precision） | 预测为该类别中真正属于该类别的比例 | TP / (TP + FP) |
| 召回率（Recall） | 真正属于该类别中被正确预测的比例 | TP / (TP + FN) |
| F1 值 | 精确率和召回率的调和平均数 | 2×P×R / (P+R) |
| 宏平均 F1 | 所有类别 F1 的算术平均（不考虑样本数量） | mean(F1_i) |
| 混淆矩阵 | 7×7 矩阵，行=真实标签，列=预测标签 | - |

### 9.3 评估结果格式

评估结果保存为 `model/eval_results.json`，格式如下：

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
  "vi": { ... },
  "overall_macro_f1": 0.855,
  "generated_at": "2026-03-31T10:30:00+00:00"
}
```

### 9.4 评估结果表（待填入）

> 训练完成后运行 `python3 scripts/evaluate.py` 自动生成，可视化页面同步更新。

**中文测试集：**

| 情感类别 | 精确率 | 召回率 | F1 |
|---------|--------|--------|-----|
| 喜悦 | 待填入 | 待填入 | 待填入 |
| 愤怒 | 待填入 | 待填入 | 待填入 |
| 悲伤 | 待填入 | 待填入 | 待填入 |
| 惊讶 | 待填入 | 待填入 | 待填入 |
| 厌恶 | 待填入 | 待填入 | 待填入 |
| 恐惧 | 待填入 | 待填入 | 待填入 |
| 中性 | 待填入 | 待填入 | 待填入 |
| **宏平均** | **-** | **-** | **-** |

**越南语测试集：**

| 情感类别 | 精确率 | 召回率 | F1 |
|---------|--------|--------|-----|
| 喜悦 | 待填入 | 待填入 | 待填入 |
| 愤怒 | 待填入 | 待填入 | 待填入 |
| 悲伤 | 待填入 | 待填入 | 待填入 |
| 惊讶 | 待填入 | 待填入 | 待填入 |
| 厌恶 | 待填入 | 待填入 | 待填入 |
| 恐惧 | 待填入 | 待填入 | 待填入 |
| 中性 | 待填入 | 待填入 | 待填入 |
| **宏平均** | **-** | **-** | **-** |

---

## 十、可视化系统

### 10.1 启动方式

```bash
# 从 project/ 目录运行
streamlit run app.py

# 或从工作区根目录
streamlit run project/app.py
```

浏览器访问 `http://localhost:8501`

### 10.2 功能页面

**单文本分析（pages/single.py）**
- 输入中文或越南语文本，自动检测语言
- 显示情感分类结果卡片（情感标签 + 置信度）
- 显示所有 7 类情感的置信度水平条形图
- 提供中越双语示例文本快速填充

**批量分析（pages/batch.py）**
- 支持上传 CSV 文件（需包含 `text` 列）
- 支持直接粘贴多行文本（每行一条）
- 显示情感类别分布饼图
- 显示中越双语情感对比柱状图
- 支持下载分析结果为 CSV

**模型评估（pages/evaluation.py）**
- 自动读取 `model/eval_results.json` 中的真实评估数据
- 若文件不存在，显示示例数据并提示运行评估脚本
- 显示宏平均精确率/召回率/F1 指标卡
- 显示各情感类别 F1 柱状图
- 显示精确率/召回率/F1 雷达图
- 显示 7×7 混淆矩阵热力图

---

## 十一、完整运行流程

### 11.1 首次运行（完整流程）

```bash
# 第一步：进入项目目录
cd project

# 第二步：安装依赖
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 第三步：生成数据集（若 data/raw/ 下已有 CSV 可跳过）
python3 data/raw/generate_seed_data.py

# 第四步：构建训练/验证/测试集划分（若 data/ 下已有 CSV 可跳过）
python3 -c "
import sys; sys.path.insert(0, '.')
from data.builder import DatasetBuilder
b = DatasetBuilder('data/raw')
train, val, test = b.build()
b.save_splits(train, val, test, 'data')
print('划分完成:', len(train), len(val), len(test))
"

# 第五步：训练模型（首次运行会自动下载 xlm-roberta-base，约 1.1GB）
# 网络受限时加 HF_ENDPOINT=https://hf-mirror.com
HF_ENDPOINT=https://hf-mirror.com python3 scripts/train.py \
    --epochs 5 \
    --batch_size 16 \
    --lr 2e-5

# 第六步：评估模型（生成 model/eval_results.json）
python3 scripts/evaluate.py

# 第七步：启动可视化系统
streamlit run app.py
```

### 11.2 后续运行（已有权重）

```bash
cd project

# 直接启动可视化（使用已有权重推理）
streamlit run app.py

# 重新评估（更新评估报告）
python3 scripts/evaluate.py
```

### 11.3 预期运行时间参考

| 步骤 | CPU 环境 | GPU 环境 |
|------|---------|---------|
| 数据集生成 | < 1 分钟 | < 1 分钟 |
| 模型下载（首次） | 取决于网速，约 10-30 分钟 | 同左 |
| 训练（5 epochs） | 约 3-8 小时 | 约 20-60 分钟 |
| 评估（1050 条） | 约 10-30 分钟 | 约 2-5 分钟 |
| 单文本推理 | < 5 秒 | < 1 秒 |

---

## 十二、常见问题

### Q1：运行训练时提示 "Network is unreachable"

**原因**：服务器无法访问 HuggingFace 官网。

**解决方案**：使用国内镜像
```bash
HF_ENDPOINT=https://hf-mirror.com python3 scripts/train.py --epochs 5 --batch_size 16
```

### Q2：提示 "ModuleNotFoundError: No module named 'torch'"

**解决方案**：
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Q3：提示 "PIL.Image has no attribute 'Resampling'"

**原因**：transformers 5.x 需要 Pillow ≥ 9.1，系统 Pillow 版本过低。

**解决方案**：代码已自动回退到 `AutoModel`/`AutoTokenizer`，无需手动处理。
若仍有问题，可降级 transformers：
```bash
pip install "transformers>=4.38.0,<5.0.0"
```

### Q4：训练时内存不足（OOM）

**解决方案**：减小批大小
```bash
python3 scripts/train.py --batch_size 8 --epochs 5
```

### Q5：可视化页面显示"示例数据"而非真实结果

**原因**：`model/eval_results.json` 不存在（尚未运行评估）。

**解决方案**：
```bash
python3 scripts/evaluate.py
```

### Q6：如何使用本地已下载的模型

```bash
# 假设模型已下载到 ./xlm-roberta-base/
python3 scripts/train.py --model_name ./xlm-roberta-base --epochs 5
```

---

## 十三、代码规范

### 13.1 注释风格

所有模块、类、函数均使用 NumPy 风格 docstring：

```python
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
        包含以下字段：
        - label (str): 最高概率情感类别
        - confidence (float): 最高概率值，值域 [0, 1]
        - scores (dict[str, float]): 所有类别概率，和为 1.0
        - language (str): "中文" 或 "越南语"
    """
```

### 13.2 类型注解

所有函数参数和返回值均使用 Python 类型注解：

```python
from __future__ import annotations  # 支持 Python 3.8+ 的前向引用

def build(
    self,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ...
```

### 13.3 错误处理约定

| 场景 | 处理方式 |
|------|---------|
| 文件不存在 | 抛出 `FileNotFoundError`，消息包含文件路径 |
| 数据格式错误 | 抛出 `DataFormatError`，消息包含路径和原因 |
| 模型权重不存在 | `logging.warning` + 回退 mock 推理 |
| 推理过程异常 | `logging.error` + 返回中性标签 |
| 训练 NaN 损失 | `logging.error` + 抛出 `TrainingError` |

### 13.4 日志规范

使用 Python 标准 `logging` 模块，统一格式：

```
%(asctime)s [%(levelname)s] %(name)s: %(message)s
示例：2026-03-31 10:30:00 [INFO] data.builder: 合并后共 7000 条（去重后）
```

### 13.5 模块导入规范

- 延迟导入重型依赖（torch、transformers），避免未安装时整体报错
- 使用 `try/except ImportError` 捕获导入失败，输出友好提示
- 脚本文件通过 `sys.path.insert(0, ...)` 确保从任意目录可运行

---

*文档版本：1.0 | 项目：中越跨语言细粒度情感分类系统 | 类型：大学生创新训练项目*
