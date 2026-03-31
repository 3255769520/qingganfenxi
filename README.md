# 中越跨语言细粒度情感分类系统

基于深度学习的跨语言细粒度情感分类及可视化项目，支持中文与越南语双语，识别 7 类细粒度情感。

## 功能特性

- 支持中文 / 越南语双语情感分析
- 7 类细粒度情感：喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性
- 基于 XLM-RoBERTa-base + 梯度反转层（GRL）实现跨语言语义对齐
- Streamlit 可视化界面：单文本分析、批量分析、模型评估

## 快速开始

```bash
cd project
pip install -r requirements.txt

# 使用国内镜像训练（首次运行自动下载模型）
HF_ENDPOINT=https://hf-mirror.com python3 scripts/train.py --epochs 5 --batch_size 16

# 评估模型
python3 scripts/evaluate.py

# 启动可视化
streamlit run app.py
```

详细说明见 [project/docs/technical_report.md](project/docs/technical_report.md)

## 项目结构

```
project/
├── app.py              # Streamlit 入口
├── data/               # 数据层（构建、预处理、Dataset）
├── model/              # 模型层（XLM-RoBERTa、训练、推理、评估）
├── pages/              # 可视化页面
├── scripts/            # 训练/评估脚本
└── docs/               # 技术文档
```

## 技术栈

- PyTorch + HuggingFace Transformers（XLM-RoBERTa-base）
- Streamlit + Plotly（可视化）
- scikit-learn（评估指标）
