import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io, sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from model.predictor import predict_batch, EMOTION_COLORS, EMOTIONS

def render():
    st.title("批量文本分析")
    st.caption("上传 CSV 文件或直接粘贴多行文本，批量获取情感分类结果")

    tab1, tab2 = st.tabs(["上传 CSV", "粘贴文本"])

    with tab1:
        uploaded = st.file_uploader("上传 CSV（需包含 text 列）", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV 文件中未找到 'text' 列，请检查格式。")
                return
            _run_batch(df["text"].dropna().tolist())

    with tab2:
        raw = st.text_area(
            "每行一条文本（中越混合均可）",
            height=180,
            placeholder="这个商品很好用！\nSản phẩm này rất tốt!\n今天心情不太好...",
        )
        if st.button("开始批量分析", type="primary", disabled=not raw.strip()):
            texts = [t.strip() for t in raw.strip().splitlines() if t.strip()]
            _run_batch(texts)

def _run_batch(texts: list[str]):
    with st.spinner(f"正在分析 {len(texts)} 条文本..."):
        results = predict_batch(texts)

    df = pd.DataFrame({
        "文本": texts,
        "语言": [r["language"] for r in results],
        "情感": [r["label"] for r in results],
        "置信度": [f"{r['confidence']*100:.1f}%" for r in results],
    })

    st.success(f"分析完成，共 {len(df)} 条")

    # 统计图区域
    col1, col2 = st.columns(2)

    with col1:
        counts = df["情感"].value_counts().reset_index()
        counts.columns = ["情感", "数量"]
        fig_pie = px.pie(
            counts, names="情感", values="数量",
            color="情感",
            color_discrete_map=EMOTION_COLORS,
            title="情感类别分布",
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(t=40, b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        lang_counts = df.groupby(["语言", "情感"]).size().reset_index(name="数量")
        fig_bar = px.bar(
            lang_counts, x="情感", y="数量", color="语言",
            barmode="group",
            title="中越双语情感对比",
            color_discrete_map={"中文": "#E63946", "越南语": "#457B9D"},
        )
        fig_bar.update_layout(margin=dict(t=40, b=0))
        st.plotly_chart(fig_bar, use_container_width=True)

    # 明细表
    st.markdown("**分析明细**")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # 下载结果
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False, encoding="utf-8-sig")
    st.download_button(
        "下载结果 CSV",
        data=csv_buf.getvalue().encode("utf-8-sig"),
        file_name="emotion_results.csv",
        mime="text/csv",
    )
