import streamlit as st

st.set_page_config(
    page_title="中越情感分析系统",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 侧边栏导航
with st.sidebar:
    st.markdown("## 🎭 中越情感分析")
    st.markdown("基于深度学习的跨语言细粒度情感分类系统")
    st.divider()
    page = st.radio(
        "功能导航",
        ["单文本分析", "批量分析", "模型评估"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("支持语言：🇨🇳 中文 / 🇻🇳 越南语")
    st.caption("情感类别：喜悦 · 愤怒 · 悲伤 · 惊讶 · 厌恶 · 恐惧 · 中性")

# 页面路由
if page == "单文本分析":
    from pages.single import render
    render()
elif page == "批量分析":
    from pages.batch import render
    render()
elif page == "模型评估":
    from pages.evaluation import render
    render()
