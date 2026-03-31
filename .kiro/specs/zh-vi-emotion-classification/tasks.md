# 实现计划：中越跨语言细粒度情感分类系统

## 概述

按模块依赖顺序，将设计文档中的各组件逐步实现并集成。每个任务粒度适中、可独立执行，测试子任务紧跟对应实现任务以尽早发现错误。

## 任务列表

- [x] 1. 环境配置：更新 requirements.txt
  - 在 `project/requirements.txt` 中追加深度学习和 NLP 依赖：`torch`、`transformers`、`scikit-learn`、`jieba`、`hypothesis`、`pytest`
  - 确保版本约束与现有 streamlit/pandas/plotly/numpy 兼容
  - _需求：2.1、3.1_

- [x] 2. 数据层：实现 DatasetBuilder
  - [x] 2.1 创建 `project/data/__init__.py` 和 `project/data/builder.py`
    - 实现 `DatasetBuilder` 类，包含 `load_raw()`、`build()`、`statistics()`、`save_splits()` 方法
    - `load_raw()` 校验文件存在性和必要列（text/label/language），不符合时抛出含路径和原因的异常
    - `build()` 执行合并→去重（按 text 字段）→按 label+language 联合分层划分（70/15/15）
    - `statistics()` 返回 `{"zh": {"喜悦": N, ...}, "vi": {...}}` 格式
    - _需求：1.1、1.2、1.3、1.4、1.5、1.6、1.7、1.8_

  - [ ]* 2.2 为 DatasetBuilder 编写属性测试（属性 1-4）
    - **属性 1：数据集覆盖所有语言与情感类别，且每类样本数满足下界**
    - **验证：需求 1.1、1.3**
    - **属性 2：分层划分保持类别比例（误差 ±5%）**
    - **验证：需求 1.4**
    - **属性 3：同一划分内无重复文本**
    - **验证：需求 1.8**
    - **属性 4：statistics() 覆盖所有语言和类别**
    - **验证：需求 1.7**
    - 测试文件：`project/tests/test_data_builder.py`，每个属性 `@settings(max_examples=100)`

  - [ ]* 2.3 为 DatasetBuilder 编写单元测试（边界情况）
    - 测试文件不存在时抛出含路径异常（需求 1.6）
    - 测试缺少必要列时抛出含原因异常（需求 1.6）
    - 测试 CSV 输出包含正确的 text/label/language 三列（需求 1.5）
    - 测试数据集总量满足 3500 条下界（需求 1.2）
    - 测试文件：`project/tests/test_data_builder.py`

- [x] 3. 数据层：实现 TextPreprocessor 和 EmotionDataset
  - [x] 3.1 创建 `project/data/preprocessor.py`
    - 实现 `TextPreprocessor` 类，`MAX_LENGTH=128`
    - `encode()` 返回 shape (1, 128) 的 input_ids 和 attention_mask
    - `encode_batch()` 返回 shape (N, 128) 的张量字典
    - `decode()` 去除特殊标记后返回原始文本（用于 round-trip 验证）
    - _需求：2.1、2.2、2.3、2.6_

  - [x] 3.2 创建 `project/data/dataset.py`
    - 定义 `LABEL2IDX`（7类情感→整数索引）和 `IDX2LABEL`
    - 实现 `EmotionDataset(torch.utils.data.Dataset)`，`__getitem__` 返回 input_ids/attention_mask/label/language_id 四字段
    - language_id：0=zh，1=vi
    - _需求：2.4、2.5_

  - [ ]* 3.3 为 TextPreprocessor 编写属性测试（属性 5、7）
    - **属性 5：编码后序列长度恒为 128**
    - **验证：需求 2.2、2.3**
    - **属性 7：编码-解码 Round-Trip**
    - **验证：需求 2.6**
    - 测试文件：`project/tests/test_preprocessor.py`

  - [ ]* 3.4 为 EmotionDataset 编写属性测试和单元测试（属性 6）
    - **属性 6：Dataset 索引访问返回正确结构（shape、值域）**
    - **验证：需求 2.5**
    - 单元测试：LABEL2IDX 与 EMOTIONS 顺序一致（需求 2.4）
    - 测试文件：`project/tests/test_preprocessor.py`

- [x] 4. 检查点：数据层验证
  - 确保所有数据层测试通过，如有问题请向用户反馈。

- [x] 5. 模型层：实现 XLMRobertaEmotionClassifier
  - [x] 5.1 创建 `project/model/xlm_roberta.py`
    - 实现 `GradientReversalFunction`（autograd.Function，反向传播乘 -λ）
    - 实现 `GradientReversalLayer`（封装 GRL，支持 lambda_ 参数，默认 1.0）
    - 实现 `EmotionClassificationHead`：Linear(768,256)→GELU→Dropout(0.1)→Linear(256,7)
    - 实现 `LanguageDiscriminator`：Linear(768,128)→GELU→Linear(128,2)
    - 实现 `XLMRobertaEmotionClassifier`：编码器+分类头+GRL+判别器，`forward()` 返回 (emotion_logits, lang_logits)
    - 实现 `save_weights()` 和 `load_weights()`，后者在文件不存在或格式不匹配时抛出含路径异常
    - _需求：3.1、3.2、3.3、3.4、3.5、3.6、3.7、3.8_

  - [ ]* 5.2 为模型层编写属性测试（属性 8）
    - **属性 8：前向传播输出形状正确（B,7）和（B,2）**
    - **验证：需求 3.2、3.3、3.4**
    - 随机批大小 B ∈ [1, 16]
    - 测试文件：`project/tests/test_model.py`

  - [ ]* 5.3 为模型层编写单元测试
    - 测试 GRL lambda=0 时梯度不反转（需求 3.5）
    - 测试模型总参数量不超过 280M（需求 3.6）
    - 测试权重文件不存在时抛出含路径异常（需求 3.8）
    - 测试文件：`project/tests/test_model.py`

- [x] 6. 训练层：实现 Trainer 和训练入口脚本
  - [x] 6.1 创建 `project/model/trainer.py`
    - 定义 `TrainerConfig` dataclass（epochs/batch_size/lr/weight_decay/emotion_loss_weight/adversarial_loss_weight/patience/save_path/device）
    - 实现 `Trainer` 类：`train()`、`_train_epoch()`、`_validate()`、`_compute_loss()`
    - `_compute_loss()` 计算加权总损失：`emotion_loss_weight * CE(emotion) + adversarial_loss_weight * CE(language)`
    - `_validate()` 计算验证集宏平均 F1
    - 早停：连续 3 个 epoch 未提升时终止（需求 4.4）
    - 最优模型保存至 `save_path`（需求 4.5）
    - NaN 损失检测：记录 epoch/batch 并抛出异常（需求 4.7）
    - 设备自动选择：`device="auto"` 时优先 GPU（需求 4.9）
    - 定义 `TrainResult` dataclass（best_macro_f1/best_epoch/save_path）
    - _需求：4.1、4.2、4.3、4.4、4.5、4.6、4.7、4.8、4.9_

  - [x] 6.2 创建 `project/scripts/__init__.py` 和 `project/scripts/train.py`
    - 使用 `argparse` 解析命令行参数：`--epochs`、`--batch_size`、`--lr`、`--save_path`、`--data_dir`
    - 串联 DatasetBuilder → TextPreprocessor → EmotionDataset → DataLoader → Trainer 完整训练流
    - 训练结束后输出最终验证集宏平均 F1、最优 epoch 和模型保存路径
    - _需求：4.8、4.6_

  - [ ]* 6.3 为训练层编写属性测试（属性 9）
    - **属性 9：总损失等于加权和（精度 1e-6）**
    - **验证：需求 4.1**
    - 测试文件：`project/tests/test_trainer.py`

  - [ ]* 6.4 为训练层编写单元测试
    - 测试早停在连续 3 个 epoch 未提升时触发（需求 4.4）
    - 测试最优模型保存逻辑（需求 4.5）
    - 测试 TrainResult 包含三个必要字段（需求 4.6）
    - 测试设备自动选择逻辑（需求 4.9）
    - 测试 NaN 损失时终止训练并记录（需求 4.7）
    - 测试文件：`project/tests/test_trainer.py`

- [x] 7. 检查点：模型层与训练层验证
  - 确保所有模型层和训练层测试通过，如有问题请向用户反馈。

- [x] 8. 推理层：替换 predictor.py 的 mock 实现
  - [x] 8.1 重写 `project/model/predictor.py`
    - 保留 `EMOTIONS`、`EMOTION_COLORS`、`detect_language()` 对外接口不变（需求 5.4）
    - 实现 `_ModelSingleton` 内部类：首次调用时加载 `model/weights/best_model.pt`，后续复用（单例模式）；文件不存在时 `logging.warning` 并返回 None（需求 5.7）
    - 重写 `predict_single()`：空白输入返回 label="中性"/confidence=1.0/其余 scores=0.0（需求 5.5）；正常输入经 TextPreprocessor→模型前向传播→softmax 得到 scores（需求 5.1、5.6）
    - 重写 `predict_batch()`：批量编码后一次前向传播，返回等长结果列表（需求 5.2、5.8）
    - 权重不存在时回退 mock 随机推理，保证前端不崩溃（需求 5.7）
    - _需求：5.1、5.2、5.3、5.4、5.5、5.6、5.7、5.8_

  - [ ]* 8.2 为推理层编写属性测试（属性 10-12）
    - **属性 10：predict_single 返回结构完整（label/confidence/scores/language 四字段）**
    - **验证：需求 5.1**
    - **属性 11：predict_batch 长度不变性**
    - **验证：需求 5.2、5.8**
    - **属性 12：scores 概率归一化（和为 1.0，精度 1e-5）**
    - **验证：需求 5.6**
    - 测试文件：`project/tests/test_predictor.py`

  - [ ]* 8.3 为推理层编写单元测试
    - 测试空字符串/纯空白输入返回中性标签（需求 5.5）
    - 测试权重文件不存在时回退 mock 不崩溃（需求 5.7）
    - 测试 EMOTIONS 和 EMOTION_COLORS 接口不变（需求 5.4）
    - 测试文件：`project/tests/test_predictor.py`

- [x] 9. 评估层：实现 Evaluator 和评估脚本
  - [x] 9.1 创建 `project/model/evaluator.py`
    - 定义 `PerClassMetrics`、`LangEvalResult`、`EvalResult` dataclass（见设计文档 4.5 节）
    - 实现 `Evaluator` 类：`evaluate()`、`save()`、`load()`、`print_summary()`
    - `evaluate()` 对中文和越南语分别调用 predictor_fn 批量推理，用 sklearn 计算 precision/recall/f1/confusion_matrix
    - `save()` 将 EvalResult 序列化为 JSON（含 generated_at ISO 8601 时间戳）保存至 `model/eval_results.json`
    - `load()` 从 JSON 反序列化为 EvalResult
    - `print_summary()` 输出宏平均 F1（中文）、宏平均 F1（越南语）、整体宏平均 F1
    - _需求：6.1、6.2、6.3、6.4、6.6、6.7_

  - [x] 9.2 创建 `project/scripts/evaluate.py`
    - 使用 `argparse` 解析参数：`--test_csv`（测试集路径）、`--output`（结果保存路径）
    - 串联 DatasetBuilder.load_raw() → Evaluator.evaluate() → Evaluator.save() → Evaluator.print_summary() 完整评估流
    - _需求：6.4、6.7_

  - [x] 9.3 更新 `project/pages/evaluation.py`
    - 在 `render()` 函数开头尝试读取 `model/eval_results.json`（通过 `Evaluator.load()`）
    - 若文件存在，使用真实评估数据替换 mock 数据，并移除"示例数据"提示
    - 若文件不存在，保留现有 mock 逻辑并显示提示信息"尚未生成评估结果，当前展示示例数据"
    - _需求：6.5_

  - [ ]* 9.4 为评估层编写属性测试（属性 13-15）
    - **属性 13：F1 等于调和平均数（精度 1e-6）**
    - **验证：需求 6.6**
    - **属性 14：EvalResult JSON Round-Trip**
    - **验证：需求 6.4**
    - **属性 15：混淆矩阵形状为 7×7**
    - **验证：需求 6.3**
    - 测试文件：`project/tests/test_evaluator.py`

  - [ ]* 9.5 为评估层编写单元测试
    - 测试 eval_results.json 不存在时前端回退 mock（需求 6.5）
    - 测试文件：`project/tests/test_evaluator.py`

- [x] 10. 检查点：推理层与评估层验证
  - 确保所有推理层和评估层测试通过，如有问题请向用户反馈。

- [x] 11. 构建原始数据集
  - [x] 11.1 创建 `project/data/raw/` 目录，编写数据收集/生成脚本或说明
    - 收集/生成满足需求的中越双语情感数据：中文 ≥3500 条，越南语 ≥3500 条，每语言每类别 ≥400 条
    - 数据格式：CSV，包含 text/label/language 三列，label 值为 EMOTIONS 中的情感类别名
    - _需求：1.1、1.2、1.3_

  - [x] 11.2 运行 DatasetBuilder 构建并保存数据集划分
    - 调用 `DatasetBuilder.build()` 生成 train.csv/val.csv/test.csv 至 `project/data/`
    - 调用 `DatasetBuilder.statistics()` 输出各类别样本数量统计报告
    - _需求：1.4、1.5、1.7_

- [x] 12. 技术文档：完善 docs/technical_report.md
  - 更新 `project/docs/technical_report.md`，使用中文撰写，涵盖六个章节：
    - 系统架构概述（含 ASCII 架构图，说明编码器/分类头/GRL 连接关系）
    - 数据集构建方法（含各类别样本数量统计表）
    - 模型结构说明（XLM-RoBERTa + 分类头 + GRL 对抗模块）
    - 训练配置（超参数、优化器、早停策略）
    - 评估结果（含中越各情感类别精确率/召回率/F1 表格，待训练完成后填入）
    - 使用说明（完整 pip install 命令和各脚本运行示例）
  - _需求：7.1、7.2、7.3、7.4、7.5_

- [x] 13. 最终检查点：全流程验证
  - 确保所有测试通过（`pytest project/tests/ -v`），如有问题请向用户反馈。

## 备注

- 标有 `*` 的子任务为可选测试任务，可跳过以加快 MVP 进度
- 每个任务均引用了具体需求条款，便于追溯
- 任务 11（构建数据集）依赖任务 2-3（数据层），任务 12（训练）依赖任务 5-6（模型层+训练层）
- 属性测试使用 `hypothesis` 库，每个属性 `@settings(max_examples=100)`，注释格式：`# Feature: zh-vi-emotion-classification, Property N: 属性描述`
