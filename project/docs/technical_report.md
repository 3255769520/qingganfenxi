# 中越跨语言细粒度情感分类系统 — 技术文档

> 版本：1.0 | 语言：中文 | 项目类型：大学生创新训练项目
> 最后更新：2026-03-31

---

## 目录

1. [项目背景与目标](#一项目背景与目标)
2. [系统架构概述](#二系统架构概述)
3. [环境配置与安装](#三环境配置与安装)
4. [数据集构建方法](#四数据集构建方法)
5. [模型结构说明](#五模型结构说明)
6. [训练流程与配置](#六训练流程与配置)
7. [推理接口说明](#七推理接口说明)
8. [评估方法与指标](#八评估方法与指标)
9. [可视化系统说明](#九可视化系统说明)
10. [完整运行流程](#十完整运行流程)
11. [常见问题与解决方案](#十一常见问题与解决方案)
12. [代码工程规范](#十二代码工程规范)
13. [评估结果记录](#十三评估结果记录)

---

## 一、项目背景与目标

### 1.1 项目简介

本项目为大学生创新训练项目，面向中文与越南语双语场景，构建基于深度学习的跨语言细粒度情感分类系统。系统能够识别 7 类细粒度情感标签：**喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性**，并通过 Streamlit 可视化界面直观展示分类结果。

### 1.2 核心问题与解决思路

| 核心问题 | 解决方案 |
|---------|---------|
| 越南语低资源，标注数据稀缺 | 构建中越双语种子数据集 + 模板扩充 |
| 中越双语语义特征对齐困难 | 梯度反转层（GRL）对抗训练 |
| 细粒度情感易混淆、精度低 | XLM-RoBERTa 深层语义表示 + 专用分类头 |
| 模型复杂度高、结果不直观 | 轻量化模型 + Streamlit 可视化界面 |

### 1.3 技术选型总览

| 组件 | 选型 | 版本要求 | 理由 |
|------|------|---------|------|
| 预训练模型 | `xlm-roberta-base` | — | 原生支持中越双语，~278M 参数，适配 CPU |
| 深度学习框架 | PyTorch | ≥2.1.0 | 生态成熟，transformers 集成方便 |
| NLP 工具库 | HuggingFace Transformers | ≥4.38.0 | XLM-RoBERTa tokenizer 和模型加载 |
| 可视化框架 | Streamlit | ≥1.32.0 | 轻量级，适合快速搭建交互界面 |
| 评估工具 | scikit-learn | ≥1.3.0 | 精确率/召回率/F1/混淆矩阵计算 |
| 图表库 | Plotly | ≥5.18.0 | 交互式图表，支持饼图/柱状图/雷达图 |

---

## 二、系统架构概述

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit 可视化前端                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  单文本分析   │  │   批量分析   │  │      模型评估         │   │
│  │  pages/      │  │  pages/      │  │  pages/evaluation.py │   │
│  │  single.py   │  │  batch.py    │  │  (读取eval_results)  │   │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘   │
└─────────┼─────────────────┼───────────────────────┼─────────────┘
          │  调用            │  调用                 │  读取
          ▼                 ▼                       ▼
┌─────────────────────────────────────┐   ┌────────────────────┐
│         推理层 (Predictor)           │   │  评估结果 JSON      │
│   model/predictor.py                │   │  model/            │
│   - predict_single(text) -> dict    │   │  eval_results.json │
│   - predict_batch(texts) -> list    │   └────────────────────┘
│   - 单例模式，首次调用加载模型        │            ▲
│   - 权重不存在时自动回退 mock 推理    │            │ 写入
└──────────────┬──────────────────────┘            │
               │  加载权重                          │
               ▼                                   │
┌─────────────────────────────────────┐   ┌────────────────────┐
│         模型层 (Model)               │   │  评估层 (Evaluator) │
│   model/xlm_roberta.py              │   │  model/evaluator.py│
│                                     │   │  scripts/          │
│   XLM-RoBERTa Encoder (~278M)       │   │  evaluate.py       │
│          │ [CLS] 向量 (768维)        │   └────────────────────┘
│    ┌─────┴──────┐                   │
│    ▼            ▼                   │
│  情感分类头    GRL(λ) + 语言判别器   │
│  (7类情感)    (中文/越南语)          │
│    │                                │
│  emotion_logits (B,7)               │
│   model/weights/best_model.pt       │
└─────────────────────────────────────┘
               ▲
               │  提供训练数据
┌─────────────────────────────────────┐
│         数据层 (DataPipeline)        │
│   data/builder.py   数据集构建       │
│   data/preprocessor.py  文本预处理  │
│   data/dataset.py   PyTorch Dataset │
│   data/raw/         原始 CSV 数据   │
└─────────────────────────────────────┘
               ▲
               │  驱动训练
┌─────────────────────────────────────┐
│         训练层 (Trainer)             │
│   model/trainer.py  训练器           │
│   scripts/train.py  命令行入口       │
└─────────────────────────────────────┘
```

### 2.2 目录结构

```
project/
├── app.py                        # Streamlit 应用入口，侧边栏路由
├── requirements.txt              # Python 依赖列表
├── sample_data.csv               # 示例数据（用于快速演示）
├── 启动教程.md                    # 快速启动说明
│
├── data/                         # 数据层
│   ├── __init__.py
│   ├── builder.py                # DatasetBuilder：加载/清洗/划分数据集
│   ├── preprocessor.py           # TextPreprocessor：XLM-RoBERTa tokenize
│   ├── dataset.py                # EmotionDataset：PyTorch Dataset 封装
│   ├── train.csv                 # 训练集（70%，约 4899 条）
│   ├── val.csv                   # 验证集（15%，约 1050 条）
│   ├── test.csv                  # 测试集（15%，约 1050 条）
│   └── raw/
│       ├── generate_seed_data.py # 数据集生成脚本（种子句+模板扩充）
│       ├── zh_emotions.csv       # 中文原始数据（3500 条，7类×500）
│       └── vi_emotions.csv       # 越南语原始数据（3500 条，7类×500）
│
├── model/                        # 模型层
│   ├── __init__.py
│   ├── xlm_roberta.py            # 模型定义：XLM-RoBERTa + GRL + 分类头
│   ├── trainer.py                # Trainer：训练循环/早停/NaN检测
│   ├── predictor.py              # 推理接口：单例加载，支持 mock 回退
│   ├── evaluator.py              # Evaluator：测试集评估，输出 JSON
│   ├── eval_results.json         # 评估结果（运行 evaluate.py 后生成）
│   └── weights/
│       └── best_model.pt         # 最优模型权重（训练后生成，不纳入 git）
│
├── pages/                        # 可视化页面
│   ├── single.py                 # 单文本分析页
│   ├── batch.py                  # 批量分析页（支持 CSV 上传/粘贴）
│   └── evaluation.py             # 模型评估页（自动读取真实/mock 数据）
│
├── scripts/                      # 命令行脚本
│   ├── __init__.py
│   ├── train.py                  # 训练入口：argparse 参数 + 完整训练流
│   └── evaluate.py               # 评估入口：测试集推理 + 保存 JSON
│
└── docs/
    └── technical_report.md       # 本技术文档
```

---

## 三、环境配置与安装

### 3.1 系统要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| Python | 3.8 | 3.10+ |
| 内存 | 8 GB | 16 GB |
| 磁盘空间 | 5 GB（含模型权重） | 10 GB |
| 网络 | 可访问 HuggingFace 或国内镜像 | — |

### 3.2 安装依赖

```bash
# 进入项目目录
cd project

# 安装所有依赖
pip install -r requirements.txt

# 若网络较慢，使用国内镜像加速
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

`requirements.txt` 包含以下依赖：

```
streamlit>=1.32.0      # Web 可视化框架
pandas>=2.0.0          # 数据处理
plotly>=5.18.0         # 交互式图表
numpy>=1.24.0          # 数值计算
torch>=2.1.0           # 深度学习框架（CPU 版）
transformers>=4.38.0   # HuggingFace NLP 工具库
scikit-learn>=1.3.0    # 评估指标计算
jieba>=0.42.1          # 中文分词辅助
pytest>=7.4.0          # 测试框架
hypothesis>=6.100.0    # 属性测试库
```

### 3.3 安装 CPU 版 PyTorch

默认 `pip install torch` 可能安装 GPU 版（体积较大）。若只需 CPU 推理：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3.4 下载预训练模型（xlm-roberta-base）

模型权重需从 HuggingFace 下载（约 1.1 GB）。

**方案一：直接下载（需访问 HuggingFace）**

```bash
# 首次运行训练脚本时会自动下载
python3 scripts/train.py --epochs 1
```

**方案二：使用国内镜像（推荐，国内环境）**

```bash
# 设置 HuggingFace 镜像环境变量
export HF_ENDPOINT=https://hf-mirror.com

# 再运行训练脚本，自动从镜像下载
python3 scripts/train.py --epochs 1
```

**方案三：手动下载后离线使用**

```bash
# 安装 huggingface_hub 下载工具
pip install huggingface_hub

# 使用镜像下载模型到本地
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('xlm-roberta-base', local_dir='./xlm-roberta-base')
"

# 修改 scripts/train.py 中的 --model_name 参数指向本地路径
python3 scripts/train.py --model_name ./xlm-roberta-base
```

---

## 四、数据集构建方法

### 4.1 数据来源与构建策略

本项目采用**内置种子句 + 模板扩充**的方式构建数据集，无需外部爬虫或付费标注：

- **种子句**：人工编写，每类约 30 条高质量句子，覆盖跨境电商评论、社交媒体留言、日常对话、新闻评论等多场景
- **中文扩充**：通过情感前缀（"真的好开心，"）+ 种子句 + 情感后缀（"这真是太棒了！"）组合，生成多样化样本
- **越南语扩充**：通过连接词变体（"Thật ra, "、"Theo tôi, " 等）前缀扩充
- **最终规模**：中文 3500 条，越南语 3500 条，共 7000 条

### 4.2 情感类别定义

| 类别 | 中文标签 | 典型场景 | 示例（中文） |
|------|---------|---------|------------|
| 0 | 喜悦 | 好消息、成功、满足 | "终于拿到了梦寐以求的 offer，激动得想哭！" |
| 1 | 愤怒 | 被欺骗、不公平对待 | "被骗了钱，这种人真的太可恨了。" |
| 2 | 悲伤 | 失去、分离、失败 | "宠物去世了，它陪了我十年，太悲伤了。" |
| 3 | 惊讶 | 意外发现、出乎意料 | "没想到多年不见的朋友就在眼前，太惊讶了！" |
| 4 | 厌恶 | 不道德行为、恶劣环境 | "看到有人虐待动物，感到极度厌恶和愤慨。" |
| 5 | 恐惧 | 危险、黑暗、未知威胁 | "一个人走夜路，感觉后面有人跟着，太害怕了。" |
| 6 | 中性 | 陈述事实、日常描述 | "今天天气一般，没什么特别的感觉。" |

### 4.3 数据格式规范

原始 CSV 文件（`data/raw/zh_emotions.csv`、`data/raw/vi_emotions.csv`）格式：

```csv
text,label,language
这个产品真的太棒了！,喜悦,zh
Sản phẩm này rất tốt!,喜悦,vi
快递又丢件了，气死我了！,愤怒,zh
```

字段约束：
- `text`：非空字符串，去除首尾空白
- `label`：必须是 7 类情感标签之一（中文名称）
- `language`：`zh`（中文）或 `vi`（越南语）

### 4.4 数据集统计

| 情感类别 | 中文（原始） | 越南语（原始） | 训练集 | 验证集 | 测试集 |
|---------|------------|--------------|--------|--------|--------|
| 喜悦 | 500 | 500 | ~700 | ~150 | ~150 |
| 愤怒 | 500 | 500 | ~700 | ~150 | ~150 |
| 悲伤 | 500 | 500 | ~700 | ~150 | ~150 |
| 惊讶 | 500 | 500 | ~700 | ~150 | ~150 |
| 厌恶 | 500 | 500 | ~700 | ~150 | ~150 |
| 恐惧 | 500 | 500 | ~700 | ~150 | ~150 |
| 中性 | 500 | 500 | ~699 | ~150 | ~150 |
| **合计** | **3500** | **3500** | **4899** | **1050** | **1050** |

### 4.5 数据划分策略

采用**分层划分（Stratified Split）**，按 `label + language` 联合分层，保证每个划分中各类别比例与总体一致：

- 训练集：70%（4899 条）
- 验证集：15%（1050 条）
- 测试集：15%（1050 条）
- 随机种子：42（保证可复现）

### 4.6 预处理流程

```
原始文本
    │
    ▼ XLMRobertaTokenizerFast.from_pretrained("xlm-roberta-base")
分词 + 编码
    │
    ▼ max_length=128, padding="max_length", truncation=True
input_ids (128,) + attention_mask (128,)
    │
    ▼ LABEL2IDX 映射
label (scalar, 0-6) + language_id (scalar, 0=zh/1=vi)
    │
    ▼
EmotionDataset.__getitem__ 返回字典
```

---

## 五、模型结构说明

### 5.1 整体结构

```
输入文本（中文或越南语）
    │
    ▼  XLMRobertaTokenizerFast
token ids + attention mask  shape: (B, 128)
    │
    ▼  XLM-RoBERTa Encoder（xlm-roberta-base）
last_hidden_state  shape: (B, 128, 768)
    │
    ▼  取第 0 个 token（[CLS] 位置）
cls_vector  shape: (B, 768)
    │
    ├─────────────────────────────────────────┐
    │                                         │
    ▼                                         ▼
EmotionClassificationHead            GradientReversalLayer(λ=1.0)
  Linear(768 → 256)                        │ 前向：恒等
  GELU 激活                                │ 反向：梯度 × (-λ)
  Dropout(0.1)                             ▼
  Linear(256 → 7)                  LanguageDiscriminator
    │                                Linear(768 → 128)
    ▼                                GELU 激活
emotion_logits (B, 7)                Linear(128 → 2)
    │                                    │
    ▼ softmax                            ▼
情感概率分布                      lang_logits (B, 2)
```

### 5.2 各子模块说明

#### EmotionClassificationHead（情感分类头）

将 [CLS] 向量映射为 7 类情感 logits，结构：

```
Linear(768, 256) → GELU → Dropout(0.1) → Linear(256, 7)
```

参数量约 0.46M。使用两层结构而非直接线性映射，增强非线性表达能力。

#### GradientReversalLayer（梯度反转层，GRL）

对抗训练的核心组件，实现语言无关特征学习：

- **前向传播**：`output = input`（恒等变换，不改变数值）
- **反向传播**：`grad_input = grad_output × (-λ)`（梯度反转）

通过 `torch.autograd.Function` 自定义实现，`λ` 默认为 1.0，可在训练过程中动态调整。

#### LanguageDiscriminator（语言判别器）

接收经过 GRL 处理的 [CLS] 向量，尝试区分中文（0）和越南语（1）：

```
Linear(768, 128) → GELU → Linear(128, 2)
```

**对抗训练机制**：
1. 判别器最小化语言分类损失 → 学习区分语言
2. GRL 将梯度反转传给编码器 → 编码器被迫让判别器无法区分语言
3. 最终编码器输出语言无关的情感特征，提升跨语言泛化能力

### 5.3 模型参数量

| 组件 | 参数量 | 占比 |
|------|--------|------|
| XLM-RoBERTa Encoder | ~278.0M | 99.8% |
| EmotionClassificationHead | ~0.46M | 0.17% |
| LanguageDiscriminator | ~0.10M | 0.04% |
| **总计** | **~278.6M** | 100% |

总参数量约 278.6M，满足设计要求（≤280M），可在普通 CPU 上运行推理。

---

## 六、训练流程与配置

### 6.1 训练命令

```bash
# 从 project/ 目录运行

# 默认参数（10 epochs，batch_size=32）
python3 scripts/train.py

# 推荐配置（CPU 环境，减小 batch_size 节省内存）
python3 scripts/train.py --epochs 5 --batch_size 16

# 完整参数示例
python3 scripts/train.py \
    --epochs 10 \
    --batch_size 16 \
    --lr 2e-5 \
    --weight_decay 0.01 \
    --emotion_loss_weight 1.0 \
    --adversarial_loss_weight 0.1 \
    --patience 3 \
    --save_path model/weights/best_model.pt \
    --data_dir data \
    --model_name xlm-roberta-base \
    --device auto

# 查看所有参数说明
python3 scripts/train.py --help
```

### 6.2 超参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 10 | 最大训练轮数，早停可能提前终止 |
| `--batch_size` | 32 | 批大小，CPU 环境建议 8-16 |
| `--lr` | 2e-5 | AdamW 学习率，微调预训练模型的标准值 |
| `--weight_decay` | 0.01 | AdamW 权重衰减，防止过拟合 |
| `--emotion_loss_weight` | 1.0 | 情感分类损失权重 |
| `--adversarial_loss_weight` | 0.1 | 语言对抗损失权重（建议 0.05-0.2） |
| `--patience` | 3 | 早停耐心值，连续 N 个 epoch 未提升则停止 |
| `--save_path` | `model/weights/best_model.pt` | 最优权重保存路径 |
| `--data_dir` | `data` | 数据目录（含 train.csv/val.csv） |
| `--model_name` | `xlm-roberta-base` | 预训练模型名称或本地路径 |
| `--device` | `auto` | 设备：auto/cpu/cuda |

### 6.3 损失函数

```
总损失 = emotion_loss_weight × CE(情感分类) + adversarial_loss_weight × CE(语言判别)
       = 1.0 × CrossEntropy(emotion_logits, labels)
       + 0.1 × CrossEntropy(lang_logits, language_ids)
```

情感分类损失权重（1.0）远大于对抗损失权重（0.1），确保模型主要优化情感分类任务。

### 6.4 优化器与梯度裁剪

- 优化器：AdamW，学习率 2e-5，权重衰减 0.01
- 梯度裁剪：`max_norm=1.0`，防止梯度爆炸

### 6.5 早停策略

验证集宏平均 F1 连续 `patience=3` 个 epoch 未提升时终止训练，自动保存历史最优权重。

### 6.6 训练输出示例

```
2026-03-31 10:00:00 [INFO] 训练设备: cpu
2026-03-31 10:05:00 [INFO] Epoch 1/10 | train_loss=1.8432 | val_macro_f1=0.4521
2026-03-31 10:05:00 [INFO]   ✓ 新最优 F1=0.4521，模型已保存至 'model/weights/best_model.pt'
2026-03-31 10:10:00 [INFO] Epoch 2/10 | train_loss=1.2341 | val_macro_f1=0.6234
2026-03-31 10:10:00 [INFO]   ✓ 新最优 F1=0.6234，模型已保存至 'model/weights/best_model.pt'
...
2026-03-31 10:35:00 [INFO] 早停触发：连续 3 个 epoch 验证集 F1 未提升，终止训练。
2026-03-31 10:35:00 [INFO] 训练结束 | 最优 val_macro_f1=0.7812（epoch 5）
```

### 6.7 NaN 损失处理

训练过程中若出现 NaN 损失，系统会：
1. 记录当前 epoch 和 batch 编号到日志
2. 抛出 `TrainingError` 异常并终止训练
3. 建议降低学习率（如 `--lr 1e-5`）后重新训练

---

## 七、推理接口说明

### 7.1 接口概览

推理接口位于 `model/predictor.py`，对外暴露三个函数和两个常量，与原 mock 版本完全兼容：

```python
# 常量
EMOTIONS: list[str]           # 7 类情感标签列表，顺序固定
EMOTION_COLORS: dict[str, str] # 情感 → 颜色映射（用于可视化）

# 函数
detect_language(text: str) -> str          # 语言检测
predict_single(text: str) -> dict          # 单文本推理
predict_batch(texts: list[str]) -> list[dict]  # 批量推理
```

### 7.2 返回值格式

`predict_single` 和 `predict_batch` 中每条结果的格式：

```python
{
    "label":      "喜悦",          # 最高概率情感类别（str）
    "confidence": 0.8732,          # 最高概率值（float，值域 [0,1]）
    "scores": {                    # 所有类别概率（dict，值之和 = 1.0）
        "喜悦": 0.8732,
        "愤怒": 0.0213,
        "悲伤": 0.0187,
        "惊讶": 0.0312,
        "厌恶": 0.0198,
        "恐惧": 0.0201,
        "中性": 0.0157,
    },
    "language":   "中文",          # "中文" 或 "越南语"（str）
}
```

### 7.3 单例加载机制

```
首次调用 predict_single / predict_batch
    │
    ▼ _ModelSingleton.get()
检查 model/weights/best_model.pt 是否存在
    │
    ├── 存在 → 加载模型 + tokenizer → 缓存到类变量 → 返回
    │
    └── 不存在 → logging.warning → 返回 None
                    │
                    ▼
              回退 mock 随机推理（保证前端不崩溃）

后续调用：直接复用已缓存的模型实例（无重复加载开销）
```

### 7.4 特殊情况处理

| 输入情况 | 处理方式 |
|---------|---------|
| 空字符串或纯空白 | 直接返回 label="中性", confidence=1.0，不经过模型 |
| 权重文件不存在 | 记录 warning，回退 mock 随机推理 |
| 模型加载异常 | 记录 error，回退 mock 随机推理 |
| 批量输入含空白文本 | 空白文本返回中性，非空文本正常推理 |

---

## 八、评估方法与指标

### 8.1 评估命令

```bash
# 从 project/ 目录运行
python3 scripts/evaluate.py --test_csv data/test.csv

# 自定义输出路径
python3 scripts/evaluate.py \
    --test_csv data/test.csv \
    --output model/eval_results.json
```

### 8.2 评估指标

对中文和越南语分别计算：

| 指标 | 说明 | 计算方式 |
|------|------|---------|
| 精确率（Precision） | 预测为该类别中真正属于该类别的比例 | TP / (TP + FP) |
| 召回率（Recall） | 真正属于该类别中被正确预测的比例 | TP / (TP + FN) |
| F1 值 | 精确率和召回率的调和平均数 | 2×P×R / (P+R) |
| 宏平均 F1 | 所有类别 F1 的算术平均（不考虑样本数量） | mean(F1_i) |
| 混淆矩阵 | 7×7 矩阵，行为真实标签，列为预测标签 | — |

### 8.3 评估结果 JSON 格式

评估结果保存至 `model/eval_results.json`，格式如下：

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

### 8.4 可视化页面自动更新

`pages/evaluation.py` 在加载时会自动检测 `model/eval_results.json`：
- **文件存在**：展示真实评估数据，显示绿色提示"已加载真实模型评估数据"
- **文件不存在**：展示 mock 示例数据，显示蓝色提示"尚未生成评估结果，当前展示示例数据"

---

## 九、可视化系统说明

### 9.1 启动方式

```bash
# 从 project/ 目录运行
streamlit run app.py

# 或从工作区根目录
streamlit run project/app.py
```

浏览器访问 `http://localhost:8501`

### 9.2 功能页面

#### 单文本分析（pages/single.py）

- 支持输入中文或越南语文本
- 自动检测语言（含中文字符判断为中文，否则为越南语）
- 展示最高概率情感类别（含 emoji 和置信度）
- 展示所有 7 类情感的概率条形图
- 提供中越双语示例文本快速填充

#### 批量分析（pages/batch.py）

- 支持上传 CSV 文件（需包含 `text` 列）
- 支持直接粘贴多行文本（每行一条）
- 展示情感类别分布饼图
- 展示中越双语情感对比柱状图
- 支持下载分析结果 CSV

#### 模型评估（pages/evaluation.py）

- 自动读取 `model/eval_results.json` 中的真实评估数据
- 展示宏平均精确率/召回率/F1 指标卡
- 展示各类别 F1 柱状图
- 展示精确率/召回率/F1 雷达图
- 展示 7×7 混淆矩阵热力图
- 支持中文/越南语切换查看

---

## 十、完整运行流程

### 10.1 首次运行（从零开始）

```bash
# ── 步骤 0：进入项目目录 ──────────────────────────────────────────
cd project

# ── 步骤 1：安装依赖 ──────────────────────────────────────────────
pip install -r requirements.txt
# CPU 版 torch（可选，若已安装 GPU 版可跳过）
pip install torch --index-url https://download.pytorch.org/whl/cpu

# ── 步骤 2：生成原始数据集 ────────────────────────────────────────
python3 data/raw/generate_seed_data.py
# 输出：data/raw/zh_emotions.csv（3500条）、data/raw/vi_emotions.csv（3500条）

# ── 步骤 3：构建训练/验证/测试集划分 ─────────────────────────────
python3 -c "
import sys; sys.path.insert(0, '.')
from data.builder import DatasetBuilder
builder = DatasetBuilder(raw_dir='data/raw')
train_df, val_df, test_df = builder.build()
builder.save_splits(train_df, val_df, test_df, output_dir='data')
print('数据集划分完成')
"
# 输出：data/train.csv、data/val.csv、data/test.csv

# ── 步骤 4：训练模型 ──────────────────────────────────────────────
# 设置国内镜像（国内环境必须）
export HF_ENDPOINT=https://hf-mirror.com

python3 scripts/train.py --epochs 5 --batch_size 16
# 输出：model/weights/best_model.pt（训练完成后）

# ── 步骤 5：评估模型 ──────────────────────────────────────────────
python3 scripts/evaluate.py --test_csv data/test.csv
# 输出：model/eval_results.json

# ── 步骤 6：启动可视化系统 ────────────────────────────────────────
streamlit run app.py
# 浏览器访问 http://localhost:8501
```

### 10.2 已有数据集，重新训练

```bash
cd project
export HF_ENDPOINT=https://hf-mirror.com
python3 scripts/train.py --epochs 10 --batch_size 16 --lr 1e-5
python3 scripts/evaluate.py
streamlit run app.py
```

### 10.3 仅启动可视化（无需训练）

```bash
cd project
streamlit run app.py
# 若无 model/weights/best_model.pt，推理页面自动使用 mock 随机结果
# 若无 model/eval_results.json，评估页面自动展示示例数据
```

---

## 十一、常见问题与解决方案

### Q1：运行训练时提示 "Network is unreachable" 或连接 HuggingFace 超时

**原因**：服务器无法直接访问 HuggingFace。

**解决方案**：

```bash
# 方案一：设置国内镜像（推荐）
export HF_ENDPOINT=https://hf-mirror.com
python3 scripts/train.py --epochs 5 --batch_size 16

# 方案二：手动下载模型后离线使用
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('xlm-roberta-base', local_dir='./xlm-roberta-base')
"
python3 scripts/train.py --model_name ./xlm-roberta-base
```

### Q2：训练时内存不足（OOM）

**解决方案**：

```bash
# 减小 batch_size
python3 scripts/train.py --batch_size 8

# 或进一步减小
python3 scripts/train.py --batch_size 4
```

### Q3：`ModuleNotFoundError: No module named 'torch'`

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Q4：`PIL.Image has no attribute 'Resampling'`（transformers 5.x 兼容问题）

**原因**：transformers 5.x 需要 Pillow ≥ 9.1，但系统 Pillow 版本过低。

**解决方案**：代码已内置兼容处理，自动回退到 `AutoModel`/`AutoTokenizer`，无需手动处理。若仍有问题：

```bash
pip install "Pillow>=9.1.0"
# 或降级 transformers
pip install "transformers>=4.38.0,<5.0.0"
```

### Q5：可视化页面推理结果是随机的

**原因**：`model/weights/best_model.pt` 不存在，系统自动回退到 mock 随机推理。

**解决方案**：完成训练后，权重文件会自动保存到该路径，重启 Streamlit 即可使用真实模型。

### Q6：评估页面显示"示例数据"

**原因**：`model/eval_results.json` 不存在。

**解决方案**：

```bash
python3 scripts/evaluate.py --test_csv data/test.csv
```

运行后刷新浏览器页面即可看到真实评估结果。

### Q7：`streamlit: command not found`

```bash
pip install streamlit
# 或使用 python -m 方式运行
python3 -m streamlit run app.py
```

---

## 十二、代码工程规范

### 12.1 模块职责划分

每个模块只做一件事，职责清晰：

| 模块 | 职责 | 不应包含 |
|------|------|---------|
| `data/builder.py` | 数据加载、清洗、划分 | 模型相关代码 |
| `data/preprocessor.py` | tokenize、编码 | 数据集划分逻辑 |
| `data/dataset.py` | PyTorch Dataset 封装 | 预处理逻辑 |
| `model/xlm_roberta.py` | 模型定义 | 训练循环 |
| `model/trainer.py` | 训练循环、早停 | 模型定义 |
| `model/predictor.py` | 推理接口 | 训练逻辑 |
| `model/evaluator.py` | 评估指标计算 | 推理逻辑 |

### 12.2 注释风格（NumPy Docstring）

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

### 12.3 类型注解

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

### 12.4 错误处理约定

```python
# 文件不存在 → FileNotFoundError，消息含路径
raise FileNotFoundError(f"加载数据文件失败: path='{path}', 原因: 文件不存在")

# 数据格式错误 → DataFormatError，消息含路径和原因
raise DataFormatError(f"加载数据文件失败: path='{path}', 原因: 缺少必要列 {missing}")

# 推理层异常 → 记录 error，回退 mock，不崩溃
logger.error("加载推理模型失败: %s，将回退至 mock 推理。", exc)

# 训练 NaN 损失 → 记录 error，抛出 TrainingError
logger.error("NaN 损失: epoch=%d, batch=%d", epoch, batch_idx)
raise TrainingError(f"NaN loss at epoch {epoch}, batch {batch_idx}")
```

### 12.5 日志规范

```python
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
```

---

## 十三、评估结果记录

> 本节在训练完成后填写。运行 `python3 scripts/evaluate.py` 后，将控制台输出的指标填入下表。

### 13.1 中文测试集结果

| 情感类别 | 精确率 | 召回率 | F1 |
|---------|--------|--------|-----|
| 喜悦 | — | — | — |
| 愤怒 | — | — | — |
| 悲伤 | — | — | — |
| 惊讶 | — | — | — |
| 厌恶 | — | — | — |
| 恐惧 | — | — | — |
| 中性 | — | — | — |
| **宏平均** | **—** | **—** | **—** |

### 13.2 越南语测试集结果

| 情感类别 | 精确率 | 召回率 | F1 |
|---------|--------|--------|-----|
| 喜悦 | — | — | — |
| 愤怒 | — | — | — |
| 悲伤 | — | — | — |
| 惊讶 | — | — | — |
| 厌恶 | — | — | — |
| 恐惧 | — | — | — |
| 中性 | — | — | — |
| **宏平均** | **—** | **—** | **—** |

### 13.3 整体指标

| 指标 | 数值 |
|------|------|
| 中文宏平均 F1 | — |
| 越南语宏平均 F1 | — |
| 整体宏平均 F1 | — |
| 训练 epochs | — |
| 最优 epoch | — |

---

*文档版本：1.0 | 项目：中越跨语言细粒度情感分类系统*
