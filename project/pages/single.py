import streamlit as st
import plotly.graph_objects as go
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from model.predictor import predict_single, EMOTION_COLORS, EMOTIONS

EXAMPLES = {
    "中文": [
        "这个产品真的太棒了，用了之后非常满意！",
        "快递慢得要死，客服态度还很差，气死我了。",
        "今天天气一般，没什么特别的感觉。",
        "突然收到了一个意外的好消息，完全没想到！",
    ],
    "越南语": [
        "Sản phẩm này thật tuyệt vời, tôi rất hài lòng!",
        "Dịch vụ quá tệ, tôi rất tức giận với cách phục vụ này.",
        "Hôm nay thời tiết bình thường, không có gì đặc biệt.",
        "Tôi rất buồn khi nghe tin này, thật sự rất đau lòng.",
    ],
}

def render():
    st.title("单文本情感分析")
    st.caption("输入一段中文或越南语文本，获取细粒度情感分类结果")

    # 示例文本快速填充
    st.markdown("**快速示例**")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("中文示例")
        for ex in EXAMPLES["中文"]:
            if st.button(ex[:18] + "…", key=f"zh_{ex[:8]}"):
                st.session_state["input_text"] = ex
    with col2:
        st.markdown("越南语示例")
        for ex in EXAMPLES["越南语"]:
            if st.button(ex[:18] + "…", key=f"vi_{ex[:8]}"):
                st.session_state["input_text"] = ex

    st.divider()

    text = st.text_area(
        "输入文本",
        value=st.session_state.get("input_text", ""),
        height=120,
        placeholder="请输入中文或越南语文本...",
    )

    if st.button("开始分析", type="primary", disabled=not text.strip()):
        with st.spinner("分析中..."):
            result = predict_single(text.strip())

        lang_badge = "🇨🇳 中文" if result["language"] == "中文" else "🇻🇳 越南语"
        st.markdown(f"**检测语言：** {lang_badge}")

        # 主结果卡片
        color = EMOTION_COLORS[result["label"]]
        st.markdown(
            f"""
            <div style="background:{color}22; border-left: 5px solid {color};
                        padding: 16px 20px; border-radius: 8px; margin: 12px 0;">
                <span style="font-size:2rem;">{_emotion_emoji(result['label'])}</span>
                <span style="font-size:1.5rem; font-weight:700; margin-left:12px;">{result['label']}</span>
                <span style="float:right; font-size:1.2rem; color:{color}; font-weight:600;">
                    置信度 {result['confidence']*100:.1f}%
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 各类别得分条形图
        scores = result["scores"]
        sorted_emotions = sorted(scores, key=scores.get, reverse=True)
        fig = go.Figure(go.Bar(
            x=[scores[e] * 100 for e in sorted_emotions],
            y=sorted_emotions,
            orientation="h",
            marker_color=[EMOTION_COLORS[e] for e in sorted_emotions],
            text=[f"{scores[e]*100:.1f}%" for e in sorted_emotions],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis_title="置信度 (%)",
            xaxis_range=[0, 110],
            height=320,
            margin=dict(l=10, r=40, t=20, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

def _emotion_emoji(label: str) -> str:
    return {"喜悦": "😊", "愤怒": "😡", "悲伤": "😢",
            "惊讶": "😲", "厌恶": "🤢", "恐惧": "😨", "中性": "😐"}.get(label, "")
