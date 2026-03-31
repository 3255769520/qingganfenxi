"""
pages/evaluation.py
-------------------
模型评估报告页面。

优先读取 model/eval_results.json 中的真实评估数据；
若文件不存在，回退至 mock 数据并显示提示信息。
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from model.predictor import EMOTIONS, EMOTION_COLORS

# 评估结果文件路径（相对于 project/ 目录）
_EVAL_RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "project", "model", "eval_results.json",
)
# 兼容从 project/ 目录直接运行的情况
_EVAL_RESULTS_PATH_ALT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "model", "eval_results.json",
)


def _load_real_metrics() -> dict | None:
    """
    尝试加载真实评估结果。

    Returns
    -------
    dict | None
        成功时返回包含 "zh" 和 "vi" 键的指标字典；
        文件不存在时返回 None。
    """
    # 尝试两个可能的路径
    for path in [_EVAL_RESULTS_PATH_ALT, _EVAL_RESULTS_PATH]:
        norm_path = os.path.normpath(path)
        if os.path.exists(norm_path):
            try:
                from model.evaluator import Evaluator, predict_batch
                from model.predictor import predict_batch as pb
                evaluator = Evaluator(predictor_fn=pb)
                result = evaluator.load(norm_path)
                return result
            except Exception:
                pass
    return None


def _mock_metrics() -> dict:
    """生成 mock 评估数据（真实结果不可用时的回退）。"""
    np.random.seed(42)
    metrics = {}
    for lang in ["中文", "越南语"]:
        precision = np.random.uniform(0.65, 0.92, len(EMOTIONS))
        recall    = np.random.uniform(0.60, 0.90, len(EMOTIONS))
        f1        = 2 * precision * recall / (precision + recall)
        metrics[lang] = pd.DataFrame({
            "情感类别": EMOTIONS,
            "精确率":   np.round(precision, 3),
            "召回率":   np.round(recall, 3),
            "F1值":     np.round(f1, 3),
        })
    return metrics


def _mock_confusion(lang: str) -> np.ndarray:
    """生成 mock 混淆矩阵。"""
    np.random.seed(0 if lang == "中文" else 1)
    n = len(EMOTIONS)
    mat = np.random.randint(2, 15, (n, n))
    np.fill_diagonal(mat, np.random.randint(40, 80, n))
    return mat


def _real_metrics_to_df(lang_result) -> pd.DataFrame:
    """将真实评估结果转换为 DataFrame 格式。"""
    rows = []
    for emotion in EMOTIONS:
        m = lang_result.per_class.get(emotion)
        if m:
            rows.append({
                "情感类别": emotion,
                "精确率":   m.precision,
                "召回率":   m.recall,
                "F1值":     m.f1,
            })
    return pd.DataFrame(rows)


def render() -> None:
    st.title("模型评估报告")

    # ── 尝试加载真实评估结果 ────────────────────────────────────────────────
    real_result = _load_real_metrics()
    using_real_data = real_result is not None

    if using_real_data:
        st.success("已加载真实模型评估数据")
        metrics_map = {
            "中文":   _real_metrics_to_df(real_result.zh),
            "越南语": _real_metrics_to_df(real_result.vi),
        }
        confusion_map = {
            "中文":   np.array(real_result.zh.confusion_matrix),
            "越南语": np.array(real_result.vi.confusion_matrix),
        }
    else:
        st.info(
            "尚未生成评估结果，当前展示示例数据。"
            "训练完成后请运行 `python scripts/evaluate.py` 生成真实评估报告。"
        )
        metrics_map   = _mock_metrics()
        confusion_map = {"中文": _mock_confusion("中文"), "越南语": _mock_confusion("越南语")}

    # ── 语言切换 ────────────────────────────────────────────────────────────
    lang = st.radio("选择语言", ["中文", "越南语"], horizontal=True)
    df_m = metrics_map[lang]

    # ── 宏平均指标卡 ────────────────────────────────────────────────────────
    macro_p = df_m["精确率"].mean()
    macro_r = df_m["召回率"].mean()
    macro_f = df_m["F1值"].mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("宏平均精确率", f"{macro_p:.3f}")
    c2.metric("宏平均召回率", f"{macro_r:.3f}")
    c3.metric("宏平均 F1",   f"{macro_f:.3f}")

    st.divider()

    # ── 各类别 F1 柱状图 ────────────────────────────────────────────────────
    fig_f1 = go.Figure(go.Bar(
        x=df_m["情感类别"],
        y=df_m["F1值"],
        marker_color=[EMOTION_COLORS[e] for e in EMOTIONS],
        text=df_m["F1值"].apply(lambda x: f"{x:.3f}"),
        textposition="outside",
    ))
    fig_f1.update_layout(
        title=f"{lang} 各情感类别 F1 值",
        yaxis_range=[0, 1.1],
        height=320,
        margin=dict(t=40, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_f1, use_container_width=True)

    # ── 精确率/召回率/F1 雷达图 ─────────────────────────────────────────────
    fig_radar = go.Figure()
    for metric_name, col in [("精确率", "精确率"), ("召回率", "召回率"), ("F1值", "F1值")]:
        fig_radar.add_trace(go.Scatterpolar(
            r=df_m[col].tolist() + [df_m[col].iloc[0]],
            theta=EMOTIONS + [EMOTIONS[0]],
            name=metric_name,
            fill="toself",
            opacity=0.5,
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1])),
        title=f"{lang} 各指标雷达图",
        height=380,
        margin=dict(t=50, b=20),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── 混淆矩阵 ────────────────────────────────────────────────────────────
    st.markdown(f"**{lang} 混淆矩阵**")
    mat = confusion_map[lang]
    fig_cm = ff.create_annotated_heatmap(
        z=mat,
        x=EMOTIONS,
        y=EMOTIONS,
        colorscale="Blues",
        showscale=True,
    )
    fig_cm.update_layout(
        xaxis_title="预测标签",
        yaxis_title="真实标签",
        height=420,
        margin=dict(t=20, b=60),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    # ── 明细表 ──────────────────────────────────────────────────────────────
    st.markdown("**各类别详细指标**")
    st.dataframe(df_m, use_container_width=True, hide_index=True)
