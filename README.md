# 中越跨语言细粒度情感分类系统

基于 XLM-RoBERTa 的中越双语细粒度情感分类系统，支持识别 7 类情感（喜悦、愤怒、悲伤、惊讶、厌恶、恐惧、中性），并提供 Streamlit 可视化界面。

## 快速开始

```bash
cd project
pip install -r requirements.txt

# 国内环境设置镜像
export HF_ENDPOINT=https://hf-mirror.com

# 训练
python3 scripts/train.py --epochs 5 --batch_size 16

# 评估
python3 scripts/evaluate.py

# 启动界面
streamlit run app.py
```

详细说明见 [project/docs/technical_report.md](project/docs/technical_report.md)
