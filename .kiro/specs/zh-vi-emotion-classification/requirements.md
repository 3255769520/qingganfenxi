# 需求文档

## 简介

本项目为大学生创新训练项目，目标是构建一套**基于深度学习的跨语言细粒度情感分类及可视化系统**，支持中文与越南语双语场景。

可视化前端（Streamlit）已完成，包含单文本分析、批量分析、模型评估三个页面，当前所有推理均为 mock（随机数）。本需求文档描述需要完成的四个核心模块：数据层、模型层、推理层、评估层，以替换 mock 实现，接入真实的 XLM-RoBERTa 跨语言情感分类模型。

---

## 词汇表

- **System**：整个中越情感分析系统，包含数据、模型、推理、评估四个子系统
- **DataPipeline**：数据预处理子系统，负责数据集构建、清洗、划分和格式化
- **Model**：基于 XLM-RoBERTa-base 的跨语言细粒度情感分类模型，含对抗学习模块
- **Trainer**：模型训练子系统，负责训练循环、验证、早停和模型保存
- **Predictor**：推理子系统，对应 `project/model/predictor.py`，负责加载模型并提供推理接口
- **Evaluator**：评估子系统，负责在测试集上计算分类指标并输出结构化结果
- **VisualizationPage**：Streamlit 可视化前端，包含单文本分析、批量分析、模型评估三个页面
- **情感类别**：7 类细粒度情感标签——喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性
- **XLM-RoBERTa**：多语言预训练语言模型（`xlm-roberta-base`），支持中文和越南语
- **对抗学习模块（GRL）**：梯度反转层（Gradient Reversal Layer），用于双语语义对齐
- **宏平均（Macro-F1）**：对所有情感类别 F1 值取算术平均，不考虑类别样本数量差异
- **混淆矩阵**：N×N 矩阵，行为真实标签，列为预测标签，用于可视化分类错误分布
- **Round-trip**：序列化后再反序列化，结果与原始数据等价的性质

---

## 需求

### 需求 1：中越双语细粒度情感数据集构建

**用户故事：** 作为研究人员，我希望拥有一个标注好的中越双语细粒度情感数据集，以便训练和评估跨语言情感分类模型。

#### 验收标准

1. THE DataPipeline SHALL 提供覆盖 7 类情感标签（喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性）的中文和越南语标注样本。
2. THE DataPipeline SHALL 确保中文样本总量不少于 3500 条，越南语样本总量不少于 3500 条。
3. THE DataPipeline SHALL 确保每种语言每个情感类别的样本数量不少于 400 条。
4. WHEN DataPipeline 执行数据划分时，THE DataPipeline SHALL 按照训练集 70%、验证集 15%、测试集 15% 的比例进行分层划分，保证每个划分中各类别比例与总体一致。
5. THE DataPipeline SHALL 将最终数据集以 CSV 格式保存，每行包含 `text`（原始文本）、`label`（情感类别名称）、`language`（`zh` 或 `vi`）三个字段。
6. WHEN DataPipeline 读取原始数据文件时，IF 文件不存在或格式不符合预期，THEN THE DataPipeline SHALL 抛出包含文件路径和错误原因的异常信息。
7. THE DataPipeline SHALL 提供数据统计报告，输出每种语言、每个情感类别的样本数量。
8. THE DataPipeline SHALL 对文本执行去重处理，确保同一划分内不存在完全相同的文本条目。

---

### 需求 2：数据预处理流水线

**用户故事：** 作为模型训练工程师，我希望有一套自动化的数据预处理脚本，以便将原始 CSV 数据转换为模型可直接消费的张量格式。

#### 验收标准

1. THE DataPipeline SHALL 使用 `xlm-roberta-base` 对应的 Tokenizer 对文本进行分词和编码。
2. WHEN 文本长度超过 128 个 token 时，THE DataPipeline SHALL 截断至 128 个 token，并保留 `[CLS]` 和 `[SEP]` 特殊标记。
3. WHEN 文本长度不足 128 个 token 时，THE DataPipeline SHALL 使用 `[PAD]` 标记填充至 128 个 token，并生成对应的 attention mask。
4. THE DataPipeline SHALL 将情感类别名称映射为整数索引（0–6），映射关系与 `EMOTIONS` 列表顺序一致。
5. THE DataPipeline SHALL 提供 `torch.utils.data.Dataset` 兼容的数据集类，支持通过索引访问单条样本，返回 `input_ids`、`attention_mask`、`label`、`language` 四个字段。
6. FOR ALL 经过编码再解码的文本样本，THE DataPipeline SHALL 保证解码结果与原始文本在去除特殊标记后语义等价（round-trip 属性）。

---

### 需求 3：XLM-RoBERTa 跨语言情感分类模型

**用户故事：** 作为算法工程师，我希望构建一个基于 XLM-RoBERTa-base 的情感分类模型，并通过对抗学习实现中越双语语义对齐，以便提升跨语言泛化能力。

#### 验收标准

1. THE Model SHALL 以 `xlm-roberta-base` 作为编码器骨干网络，提取文本的上下文语义表示。
2. THE Model SHALL 在编码器输出的 `[CLS]` 向量之上添加分类头，输出 7 个情感类别的 logits。
3. THE Model SHALL 包含梯度反转层（GRL）和语言判别器，接收 `[CLS]` 向量作为输入，输出语言类别（中文或越南语）的 logits。
4. WHEN Model 进行前向传播时，THE Model SHALL 同时返回情感分类 logits 和语言判别 logits。
5. THE Model SHALL 支持通过参数控制 GRL 的梯度反转系数 λ（lambda），默认值为 1.0。
6. THE Model SHALL 的总参数量在加载 `xlm-roberta-base` 权重后不超过 280M，以适配普通 CPU 推理。
7. WHEN Model 在 CPU 环境下对单条文本进行推理时，THE Model SHALL 在 5 秒内返回结果。
8. IF Model 加载预训练权重失败，THEN THE Model SHALL 抛出包含权重文件路径和失败原因的异常。

---

### 需求 4：模型训练与验证流程

**用户故事：** 作为模型训练工程师，我希望有一套完整的训练脚本，以便对模型进行端到端训练、验证和保存。

#### 验收标准

1. THE Trainer SHALL 使用情感分类交叉熵损失与语言对抗损失的加权和作为总损失函数，权重比例可通过配置参数调整，默认情感损失权重为 1.0，对抗损失权重为 0.1。
2. THE Trainer SHALL 使用 AdamW 优化器，默认学习率为 2e-5，权重衰减为 0.01。
3. THE Trainer SHALL 在每个 epoch 结束后，在验证集上计算宏平均 F1 值，并将结果输出到控制台。
4. WHEN 验证集宏平均 F1 值连续 3 个 epoch 未提升时，THE Trainer SHALL 触发早停并终止训练。
5. WHEN 验证集宏平均 F1 值达到历史最优时，THE Trainer SHALL 将模型权重保存至指定路径（默认 `project/model/weights/best_model.pt`）。
6. THE Trainer SHALL 在训练结束后输出最终验证集宏平均 F1 值、最优 epoch 编号和对应的模型保存路径。
7. IF 训练过程中出现 NaN 损失，THEN THE Trainer SHALL 记录当前 epoch 和 batch 编号，并终止训练。
8. THE Trainer SHALL 支持通过命令行参数指定训练轮数（epochs）、批大小（batch_size）、学习率（lr）和模型保存路径。
9. WHERE GPU 可用时，THE Trainer SHALL 自动将模型和数据迁移至 GPU 进行训练；WHILE 仅 CPU 可用时，THE Trainer SHALL 在 CPU 上完成训练。

---

### 需求 5：推理接口替换（Predictor）

**用户故事：** 作为前端开发者，我希望 `project/model/predictor.py` 中的接口替换为真实模型推理，以便可视化页面展示真实的情感分类结果。

#### 验收标准

1. THE Predictor SHALL 实现 `predict_single(text: str) -> dict` 函数，返回包含 `label`（str）、`confidence`（float）、`scores`（dict，键为情感类别名，值为概率）、`language`（str）四个字段的字典。
2. THE Predictor SHALL 实现 `predict_batch(texts: list[str]) -> list[dict]` 函数，返回与输入文本列表等长的预测结果列表。
3. WHEN Predictor 首次被调用时，THE Predictor SHALL 从 `project/model/weights/best_model.pt` 加载模型权重，后续调用复用已加载的模型实例（单例模式）。
4. THE Predictor SHALL 保持 `EMOTIONS` 列表和 `EMOTION_COLORS` 字典的对外接口不变，以保证现有可视化页面无需修改。
5. WHEN predict_single 接收到空字符串或仅含空白字符的输入时，THE Predictor SHALL 返回标签为"中性"、置信度为 1.0、其余类别得分为 0.0 的结果。
6. THE Predictor 中 `scores` 字典的所有值之和 SHALL 等于 1.0（在浮点精度 1e-5 范围内）。
7. IF 模型权重文件不存在，THEN THE Predictor SHALL 输出警告日志并回退至 mock 随机推理，保证前端页面不崩溃。
8. WHEN predict_batch 接收到包含 N 条文本的列表时，THE Predictor SHALL 返回恰好包含 N 个字典的列表（长度不变性）。

---

### 需求 6：测试集评估与指标生成（Evaluator）

**用户故事：** 作为研究人员，我希望在测试集上运行完整评估，生成精确率、召回率、F1 和混淆矩阵，以便接入可视化页面展示真实模型性能。

#### 验收标准

1. THE Evaluator SHALL 在测试集上对中文和越南语样本分别计算每个情感类别的精确率（Precision）、召回率（Recall）和 F1 值。
2. THE Evaluator SHALL 计算中文和越南语各自的宏平均精确率、宏平均召回率和宏平均 F1 值。
3. THE Evaluator SHALL 为中文和越南语各生成一个 7×7 的混淆矩阵，行为真实标签，列为预测标签。
4. THE Evaluator SHALL 将评估结果以 JSON 格式保存至 `project/model/eval_results.json`，结构包含 `zh` 和 `vi` 两个键，每个键下包含 `per_class`（各类别指标）和 `confusion_matrix`（混淆矩阵）。
5. WHEN VisualizationPage 的模型评估页面加载时，THE VisualizationPage SHALL 优先读取 `eval_results.json` 中的真实评估数据；IF 文件不存在，THEN THE VisualizationPage SHALL 回退至 mock 数据并显示提示信息。
6. FOR ALL 情感类别，THE Evaluator 计算的 F1 值 SHALL 等于对应精确率和召回率的调和平均数（在浮点精度 1e-6 范围内）。
7. THE Evaluator SHALL 在评估完成后，将宏平均 F1（中文）、宏平均 F1（越南语）和整体宏平均 F1 输出至控制台。

---

### 需求 7：技术文档

**用户故事：** 作为项目成员，我希望有一份完整的中文技术文档，记录系统架构、各模块实现细节和使用方法，以便团队成员理解和复现实验。

#### 验收标准

1. THE System SHALL 提供一份 `docs/technical_report.md` 文档，使用中文撰写，涵盖系统架构概述、数据集构建方法、模型结构说明、训练配置、评估结果和使用说明六个章节。
2. THE System SHALL 在文档中提供完整的环境安装命令（`pip install` 指令）和各脚本的运行命令示例。
3. THE System SHALL 在文档中包含模型结构示意图（文字描述或 ASCII 图），说明 XLM-RoBERTa 编码器、分类头和 GRL 对抗模块的连接关系。
4. THE System SHALL 在文档中记录数据集各类别样本数量统计表。
5. THE System SHALL 在文档中记录最终测试集评估结果表，包含中文和越南语各情感类别的精确率、召回率和 F1 值。
