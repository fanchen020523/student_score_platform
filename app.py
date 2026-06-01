from pathlib import Path
from datetime import datetime
import json

import joblib
import pandas as pd
import streamlit as st


# =========================
# 基础路径配置
# =========================
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "model" / "student_model.pkl"
METRICS_PATH = BASE_DIR / "model" / "model_metrics.json"
EVALUATION_PATH = BASE_DIR / "model" / "evaluation_results.csv"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "model" / "feature_importance.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

HISTORY_PATH = OUTPUT_DIR / "prediction_history.csv"


# =========================
# 页面基础设置
# =========================
st.set_page_config(
    page_title="学生成绩预测系统",
    page_icon="🎓",
    layout="wide"
)
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #1f2937;
    font-weight: 800;
}

h2, h3 {
    color: #374151;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    border: 1px solid #e5e7eb;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

section[data-testid="stSidebar"] {
    background-color: #f8fafc;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================
# 加载模型与通用函数
# =========================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"没有找到模型文件：{MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)


model = load_model()


def get_level(score):
    if score >= 16:
        return "优秀"
    elif score >= 12:
        return "良好"
    elif score >= 10:
        return "及格"
    else:
        return "不及格"


def get_risk(score):
    if score >= 16:
        return "低风险"
    elif score >= 12:
        return "较低风险"
    elif score >= 10:
        return "中等风险"
    else:
        return "高风险"


def save_prediction_history(input_data, prediction, level, risk):
    record_df = input_data.copy()

    record_df.insert(0, "预测时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    record_df["预测成绩G3"] = prediction
    record_df["成绩等级"] = level
    record_df["学业风险"] = risk

    if HISTORY_PATH.exists():
        record_df.to_csv(
            HISTORY_PATH,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8-sig"
        )
    else:
        record_df.to_csv(
            HISTORY_PATH,
            index=False,
            encoding="utf-8-sig"
        )


# =========================
# 页面标题与导航
# =========================
st.title("🎓 学生成绩预测系统")
st.write("本系统基于机器学习模型，根据学生的学习情况、家庭背景和阶段成绩预测最终成绩。")

page = st.sidebar.radio(
    "请选择功能",
    ["首页", "成绩预测", "批量预测", "预测记录", "数据分析", "模型评估", "特征重要性", "项目介绍", "模型说明"]
)
st.sidebar.divider()

st.sidebar.info("""
**项目名称：**  
学生成绩预测与学业风险预警平台

**技术栈：**  
Python / pandas / scikit-learn / Streamlit

**预测目标：**  
G3 最终成绩
""")


# =========================
# 首页
# =========================
if page == "首页":
    st.markdown("""
    # 🎓 基于机器学习的学生成绩预测与学业风险预警平台

    本系统基于 UCI Student Performance 数据集，使用机器学习模型预测学生最终成绩 G3，
    并根据预测结果给出成绩等级、学业风险和个性化学习建议。
    """)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("数据集", "student-mat.csv")

    with col2:
        st.metric("预测目标", "G3 最终成绩")

    with col3:
        st.metric("模型方法", "随机森林回归")

    with col4:
        st.metric("成绩范围", "0 - 20 分")

    st.divider()

    st.subheader("📌 平台主要功能")

    col5, col6, col7 = st.columns(3)

    with col5:
        st.info("""
        **单个成绩预测**

        输入学生基本信息、学习情况和阶段成绩，预测最终成绩 G3。
        """)

    with col6:
        st.success("""
        **批量预测**

        上传 CSV 文件，一次性预测多名学生成绩，并生成风险等级。
        """)

    with col7:
        st.warning("""
        **学业风险预警**

        根据预测成绩划分低风险、中等风险和高风险学生。
        """)

    col8, col9, col10 = st.columns(3)

    with col8:
        st.info("""
        **数据分析**

        展示成绩分布、学习时间、缺勤次数、挂科次数等因素与成绩的关系。
        """)

    with col9:
        st.success("""
        **模型评估**

        展示 MAE、RMSE、R² 等模型评价指标。
        """)

    with col10:
        st.warning("""
        **特征重要性**

        分析哪些因素对最终成绩预测影响最大。
        """)

    st.divider()

    st.subheader("🚀 使用说明")

    st.write("""
    你可以通过左侧菜单选择不同功能页面：

    - 如果要预测单个学生成绩，请进入 **成绩预测**
    - 如果要上传多个学生数据，请进入 **批量预测**
    - 如果要查看历史预测结果，请进入 **预测记录**
    - 如果要查看数据规律，请进入 **数据分析**
    - 如果要展示模型效果，请进入 **模型评估**
    - 如果要解释模型预测依据，请进入 **特征重要性**
    """)

    st.success("系统已准备就绪，请从左侧菜单选择功能开始使用。")


# =========================
# 单个成绩预测
# =========================
elif page == "成绩预测":
    st.header("📌 输入学生信息")

    col1, col2, col3 = st.columns(3)

    with col1:
        sex = st.selectbox("性别", ["F", "M"], format_func=lambda x: "女" if x == "F" else "男")
        age = st.slider("年龄", 15, 22, 17)
        address = st.selectbox("居住地址", ["U", "R"], format_func=lambda x: "城市" if x == "U" else "农村")
        famsize = st.selectbox("家庭规模", ["LE3", "GT3"], format_func=lambda x: "小于等于3人" if x == "LE3" else "大于3人")
        Pstatus = st.selectbox("父母同居状态", ["T", "A"], format_func=lambda x: "同居" if x == "T" else "分居")

    with col2:
        Medu = st.selectbox("母亲教育水平", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("父亲教育水平", [0, 1, 2, 3, 4])
        studytime = st.selectbox(
            "每周学习时间",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "少于2小时",
                2: "2到5小时",
                3: "5到10小时",
                4: "10小时以上"
            }[x]
        )
        failures = st.selectbox("过去挂科次数", [0, 1, 2, 3])
        absences = st.number_input("缺勤次数", min_value=0, max_value=100, value=4)

    with col3:
        G1 = st.number_input("第一阶段成绩 G1", min_value=0, max_value=20, value=10)
        G2 = st.number_input("第二阶段成绩 G2", min_value=0, max_value=20, value=12)
        famrel = st.slider("家庭关系质量", 1, 5, 4)
        freetime = st.slider("课余时间", 1, 5, 3)
        goout = st.slider("外出社交频率", 1, 5, 3)

    st.subheader("其他信息")

    col4, col5, col6 = st.columns(3)

    with col4:
        schoolsup = st.selectbox("是否有学校额外辅导", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")
        famsup = st.selectbox("是否有家庭教育支持", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")
        paid = st.selectbox("是否参加付费补习", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")

    with col5:
        activities = st.selectbox("是否参加课外活动", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")
        higher = st.selectbox("是否想接受高等教育", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")
        internet = st.selectbox("家中是否有网络", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")

    with col6:
        romantic = st.selectbox("是否有恋爱关系", ["yes", "no"], format_func=lambda x: "是" if x == "yes" else "否")
        Dalc = st.slider("工作日饮酒频率", 1, 5, 1)
        Walc = st.slider("周末饮酒频率", 1, 5, 2)
        health = st.slider("健康状况", 1, 5, 4)

    input_data = pd.DataFrame([{
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
        "G1": G1,
        "G2": G2
    }])

    st.divider()

    if st.button("开始预测", type="primary"):
        prediction = model.predict(input_data)[0]
        prediction = round(float(prediction), 2)
        prediction = max(0, min(20, prediction))

        level = get_level(prediction)
        risk = get_risk(prediction)

        save_prediction_history(input_data, prediction, level, risk)

        st.subheader("📊 预测结果")
        st.success("本次预测记录已保存到 outputs/prediction_history.csv")

        col_result1, col_result2, col_result3 = st.columns(3)

        with col_result1:
            st.metric("预测最终成绩 G3", prediction)

        with col_result2:
            st.metric("成绩等级", level)

        with col_result3:
            st.metric("学业风险", risk)

        st.subheader("📈 成绩可视化")

        score_ratio = prediction / 20
        score_ratio = max(0, min(score_ratio, 1))

        st.progress(score_ratio)

        score_percent = round(score_ratio * 100, 1)
        st.write(f"预测成绩完成度：**{score_percent}%**")

        if prediction >= 16:
            st.success("成绩处于优秀区间，整体表现较好。")
        elif prediction >= 12:
            st.info("成绩处于良好区间，仍有进一步提升空间。")
        elif prediction >= 10:
            st.warning("成绩处于及格区间，需要继续巩固基础。")
        else:
            st.error("成绩低于及格线，存在较高学业风险。")

        st.subheader("📌 个性化学习建议")

        suggestions = []

        if prediction < 10:
            st.error("总体判断：该学生存在较高学业风险，需要重点关注。")
            suggestions.append("预测成绩低于及格线，建议尽快制定补救学习计划。")
        elif prediction < 12:
            st.warning("总体判断：该学生成绩处于及格边缘，需要进一步巩固。")
            suggestions.append("成绩处于及格边缘，建议加强薄弱知识点训练。")
        elif prediction < 16:
            st.info("总体判断：该学生学习情况较稳定，但仍有提升空间。")
            suggestions.append("当前成绩较稳定，建议继续保持学习节奏，并适当提高学习效率。")
        else:
            st.success("总体判断：该学生预测成绩较优秀。")
            suggestions.append("预测成绩较优秀，建议继续保持良好的学习习惯。")

        if absences >= 10:
            suggestions.append("缺勤次数较多，建议提高出勤率，避免错过关键课程内容。")
        elif absences >= 5:
            suggestions.append("存在一定缺勤情况，建议减少非必要请假。")

        if studytime == 1:
            suggestions.append("每周学习时间较少，建议增加课后学习时间。")
        elif studytime == 2:
            suggestions.append("学习时间处于中等水平，可以适当增加复习和练习时间。")

        if failures >= 2:
            suggestions.append("过去挂科次数较多，建议进行针对性辅导和阶段性检测。")
        elif failures == 1:
            suggestions.append("曾有挂科记录，建议重点复习基础知识，避免再次出现不及格。")

        if G1 < 10 and G2 < 10:
            suggestions.append("G1 和 G2 阶段成绩都偏低，说明基础掌握不够稳定，建议系统复习前期内容。")
        elif G1 < 10:
            suggestions.append("第一阶段成绩偏低，建议回顾前期知识点。")
        elif G2 < 10:
            suggestions.append("第二阶段成绩偏低，建议重点分析近期学习问题。")

        if G2 > G1:
            suggestions.append("G2 相比 G1 有提升，说明学习状态正在改善，建议继续保持。")
        elif G2 < G1:
            suggestions.append("G2 相比 G1 有下降，建议分析近期学习效率、出勤和复习情况。")

        if famsup == "no":
            suggestions.append("家庭教育支持较少，建议加强与老师、同学或学习小组的交流。")

        if schoolsup == "no" and prediction < 12:
            suggestions.append("当前存在一定学业风险，可以考虑参加学校额外辅导。")

        if goout >= 4:
            suggestions.append("外出社交频率较高，建议合理安排娱乐和学习时间。")

        if health <= 2:
            suggestions.append("健康状况较低，建议注意休息和身体状态，避免影响学习效率。")

        suggestions = list(dict.fromkeys(suggestions))

        st.write("系统根据本次输入信息生成以下建议：")

        for index, suggestion in enumerate(suggestions, start=1):
            st.write(f"{index}. {suggestion}")

        st.subheader("本次输入数据")
        st.dataframe(input_data, use_container_width=True)


# =========================
# 批量预测
# =========================
elif page == "批量预测":
    st.header("📂 批量学生成绩预测")

    st.write("""
    本功能支持上传多个学生的信息表格，系统会自动预测每个学生的最终成绩，
    并生成成绩等级和学业风险等级。
    """)

    required_columns = [
        "sex", "age", "address", "famsize", "Pstatus",
        "Medu", "Fedu", "studytime", "failures",
        "schoolsup", "famsup", "paid", "activities",
        "higher", "internet", "romantic",
        "famrel", "freetime", "goout",
        "Dalc", "Walc", "health",
        "absences", "G1", "G2"
    ]

    st.subheader("📌 上传要求")

    st.write("上传的 CSV 文件至少需要包含以下字段：")
    st.code(", ".join(required_columns))

    st.info("如果你直接上传原始的 student-mat.csv，分隔符请选择“分号 ;”。")

    template_df = pd.DataFrame([{
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 4,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "yes",
        "famsup": "no",
        "paid": "no",
        "activities": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 2,
        "health": 4,
        "absences": 4,
        "G1": 10,
        "G2": 12
    }])

    template_csv = template_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="下载批量预测 CSV 模板",
        data=template_csv,
        file_name="batch_prediction_template.csv",
        mime="text/csv"
    )

    st.divider()

    sep_option = st.selectbox(
        "请选择 CSV 文件分隔符",
        ["分号 ;（UCI 原始数据常用）", "逗号 ,（普通 CSV 常用）"]
    )

    sep = ";" if sep_option.startswith("分号") else ","

    uploaded_file = st.file_uploader(
        "请上传学生信息 CSV 文件",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=sep)

            st.subheader("📄 原始上传数据")
            st.dataframe(batch_df.head(), use_container_width=True)

            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:
                st.error("上传文件缺少以下必要字段：")
                st.write(missing_columns)
                st.warning("请检查 CSV 文件列名是否和系统要求一致。")
            else:
                input_batch = batch_df[required_columns].copy()

                predictions = model.predict(input_batch)

                result_df = batch_df.copy()
                result_df["预测成绩G3"] = [
                    max(0, min(20, round(float(pred), 2))) for pred in predictions
                ]

                result_df["成绩等级"] = result_df["预测成绩G3"].apply(get_level)
                result_df["学业风险"] = result_df["预测成绩G3"].apply(get_risk)

                if "G3" in result_df.columns:
                    result_df["真实成绩G3"] = result_df["G3"]
                    result_df["预测误差"] = result_df["真实成绩G3"] - result_df["预测成绩G3"]
                    result_df["预测误差"] = result_df["预测误差"].round(2)

                st.success("批量预测完成！")

                st.subheader("📊 批量预测结果")
                st.dataframe(result_df, use_container_width=True)

                st.subheader("📈 风险等级统计")

                risk_count = result_df["学业风险"].value_counts().reset_index()
                risk_count.columns = ["学业风险", "人数"]

                st.table(risk_count)
                st.bar_chart(risk_count.set_index("学业风险"))

                st.subheader("📥 下载预测结果")

                result_csv = result_df.to_csv(index=False).encode("utf-8-sig")

                st.download_button(
                    label="下载批量预测结果 CSV",
                    data=result_csv,
                    file_name="batch_prediction_results.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error("文件读取或批量预测失败，请检查 CSV 格式是否正确。")
            st.exception(e)


# =========================
# 预测记录
# =========================
elif page == "预测记录":
    st.header("🧾 学生预测记录")

    st.write("""
    本页面用于查看系统保存的单个学生预测历史记录。
    每次在“成绩预测”页面点击“开始预测”后，系统都会自动保存一条记录。
    """)

    if HISTORY_PATH.exists():
        history_df = pd.read_csv(HISTORY_PATH)

        st.success("已读取预测历史记录。")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("累计预测次数", len(history_df))

        with col2:
            avg_score = history_df["预测成绩G3"].mean()
            st.metric("平均预测成绩", round(avg_score, 2))

        with col3:
            high_risk_count = (history_df["学业风险"] == "高风险").sum()
            st.metric("高风险学生次数", int(high_risk_count))

        st.divider()

        st.subheader("📄 历史预测明细")

        if "预测时间" in history_df.columns:
            history_df = history_df.sort_values("预测时间", ascending=False)

        st.dataframe(history_df, use_container_width=True)

        st.subheader("📥 下载预测记录")

        history_csv = history_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="下载预测记录 CSV",
            data=history_csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:
        st.info("当前还没有预测记录。请先进入“成绩预测”页面完成一次预测。")


# =========================
# 数据分析
# =========================
elif page == "数据分析":
    st.header("📊 学生成绩数据分析")

    st.write("""
    本页面用于对 UCI Student Performance 数据集中的数学成绩数据进行探索性分析，
    帮助理解学生成绩分布、学习时间、缺勤次数、挂科次数等因素与最终成绩 G3 之间的关系。
    这些分析结果可以作为模型训练和课堂汇报中的数据支撑。
    """)

    if not DATA_PATH.exists():
        st.warning("暂未找到 data/student-mat.csv，请确认数据文件已经放入项目的 data 文件夹。")
        st.info(f"系统当前查找路径：{DATA_PATH}")
    else:
        try:
            data_df = pd.read_csv(DATA_PATH, sep=";")
        except Exception as e:
            st.error("数据文件读取失败，请检查 student-mat.csv 是否为分号分隔的 UCI 原始数据格式。")
            st.exception(e)
            st.stop()

        analysis_required_columns = ["G1", "G2", "G3", "studytime", "absences", "failures"]
        analysis_missing_columns = [
            col for col in analysis_required_columns
            if col not in data_df.columns
        ]

        if analysis_missing_columns:
            st.error("数据分析页面缺少以下必要字段：")
            st.write(analysis_missing_columns)
            st.warning("请确认当前使用的是 UCI Student Performance 的 student-mat.csv 原始数据。")
        else:
            st.subheader("1. 数据集概览")

            total_students = len(data_df)
            total_columns = len(data_df.columns)
            avg_g3 = round(float(data_df["G3"].mean()), 2)
            pass_rate = round(float((data_df["G3"] >= 10).mean() * 100), 1)
            high_risk_rate = round(float((data_df["G3"] < 10).mean() * 100), 1)

            col_a, col_b, col_c, col_d, col_e = st.columns(5)

            with col_a:
                st.metric("学生样本数", total_students)
            with col_b:
                st.metric("数据字段数", total_columns)
            with col_c:
                st.metric("G3 平均分", avg_g3)
            with col_d:
                st.metric("及格率", f"{pass_rate}%")
            with col_e:
                st.metric("高风险占比", f"{high_risk_rate}%")

            st.write("数据预览：")
            st.dataframe(data_df.head(10), use_container_width=True)

            st.subheader("2. 成绩分布分析")

            col_score1, col_score2 = st.columns(2)

            with col_score1:
                st.write("**最终成绩 G3 分布**")
                g3_count = (
                    data_df["G3"]
                    .value_counts()
                    .sort_index()
                    .reindex(range(0, 21), fill_value=0)
                )
                g3_count_df = pd.DataFrame({"人数": g3_count})
                st.bar_chart(g3_count_df)

            with col_score2:
                st.write("**G1、G2、G3 描述性统计**")
                score_summary = data_df[["G1", "G2", "G3"]].describe().T
                score_summary = score_summary.rename(columns={
                    "count": "样本数",
                    "mean": "平均值",
                    "std": "标准差",
                    "min": "最小值",
                    "25%": "25%分位数",
                    "50%": "中位数",
                    "75%": "75%分位数",
                    "max": "最大值"
                })
                st.dataframe(score_summary.round(2), use_container_width=True)

            stage_avg_df = pd.DataFrame({
                "阶段": ["G1 第一阶段", "G2 第二阶段", "G3 最终成绩"],
                "平均成绩": [
                    data_df["G1"].mean(),
                    data_df["G2"].mean(),
                    data_df["G3"].mean()
                ]
            })
            stage_avg_df["平均成绩"] = stage_avg_df["平均成绩"].round(2)

            st.write("**三个阶段平均成绩变化**")
            st.line_chart(stage_avg_df.set_index("阶段"))

            st.subheader("3. 学习时间与最终成绩关系")

            studytime_map = {
                1: "少于2小时",
                2: "2到5小时",
                3: "5到10小时",
                4: "10小时以上"
            }

            study_df = (
                data_df
                .groupby("studytime")["G3"]
                .agg(["count", "mean", "median"])
                .reset_index()
            )
            study_df["学习时间"] = study_df["studytime"].map(studytime_map)
            study_df = study_df.rename(columns={
                "count": "人数",
                "mean": "平均G3成绩",
                "median": "G3中位数"
            })
            study_df["平均G3成绩"] = study_df["平均G3成绩"].round(2)
            study_df["G3中位数"] = study_df["G3中位数"].round(2)

            col_study1, col_study2 = st.columns(2)

            with col_study1:
                st.bar_chart(study_df.set_index("学习时间")[["平均G3成绩"]])

            with col_study2:
                st.dataframe(
                    study_df[["学习时间", "人数", "平均G3成绩", "G3中位数"]],
                    use_container_width=True
                )

            st.info("学习时间分析可以用于说明：学习投入程度与最终成绩之间存在一定关系，但成绩还会受到阶段成绩、出勤、家庭支持等多种因素共同影响。")

            st.subheader("4. 缺勤次数与最终成绩关系")

            absence_df = data_df.copy()
            absence_df["缺勤区间"] = pd.cut(
                absence_df["absences"],
                bins=[-1, 0, 5, 10, 20, 1000],
                labels=["0次", "1-5次", "6-10次", "11-20次", "20次以上"]
            )

            absence_group_df = (
                absence_df
                .groupby("缺勤区间", observed=False)["G3"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"count": "人数", "mean": "平均G3成绩"})
            )
            absence_group_df["平均G3成绩"] = absence_group_df["平均G3成绩"].round(2)

            col_abs1, col_abs2 = st.columns(2)

            with col_abs1:
                st.bar_chart(absence_group_df.set_index("缺勤区间")[["平均G3成绩"]])

            with col_abs2:
                st.dataframe(absence_group_df, use_container_width=True)

            st.subheader("5. 过去挂科次数与最终成绩关系")

            failure_df = (
                data_df
                .groupby("failures")["G3"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"failures": "过去挂科次数", "count": "人数", "mean": "平均G3成绩"})
            )
            failure_df["平均G3成绩"] = failure_df["平均G3成绩"].round(2)
            failure_df["过去挂科次数"] = failure_df["过去挂科次数"].astype(str)

            col_fail1, col_fail2 = st.columns(2)

            with col_fail1:
                st.bar_chart(failure_df.set_index("过去挂科次数")[["平均G3成绩"]])

            with col_fail2:
                st.dataframe(failure_df, use_container_width=True)

            st.warning("如果过去挂科次数越多，平均 G3 越低，可以在汇报中说明历史学业表现是学业风险预警的重要参考因素。")

            st.subheader("6. 分类特征对最终成绩的影响")

            category_options = {
                "性别 sex": ("sex", {"F": "女", "M": "男"}),
                "居住地址 address": ("address", {"U": "城市", "R": "农村"}),
                "是否有学校额外辅导 schoolsup": ("schoolsup", {"yes": "是", "no": "否"}),
                "是否有家庭教育支持 famsup": ("famsup", {"yes": "是", "no": "否"}),
                "是否参加付费补习 paid": ("paid", {"yes": "是", "no": "否"}),
                "是否想接受高等教育 higher": ("higher", {"yes": "是", "no": "否"}),
                "家中是否有网络 internet": ("internet", {"yes": "是", "no": "否"}),
                "是否有恋爱关系 romantic": ("romantic", {"yes": "是", "no": "否"})
            }

            selected_category = st.selectbox(
                "请选择一个分类特征进行分析",
                list(category_options.keys())
            )

            selected_column, selected_mapping = category_options[selected_category]

            if selected_column in data_df.columns:
                category_df = (
                    data_df
                    .groupby(selected_column)["G3"]
                    .agg(["count", "mean"])
                    .reset_index()
                    .rename(columns={selected_column: "类别", "count": "人数", "mean": "平均G3成绩"})
                )
                category_df["类别"] = category_df["类别"].map(selected_mapping).fillna(category_df["类别"])
                category_df["平均G3成绩"] = category_df["平均G3成绩"].round(2)

                col_cat1, col_cat2 = st.columns(2)

                with col_cat1:
                    st.bar_chart(category_df.set_index("类别")[["平均G3成绩"]])

                with col_cat2:
                    st.dataframe(category_df, use_container_width=True)
            else:
                st.warning(f"当前数据集中没有找到字段：{selected_column}")

            st.subheader("7. 数值特征相关性分析")

            numeric_df = data_df.select_dtypes(include="number")

            if "G3" in numeric_df.columns:
                corr_series = numeric_df.corr()["G3"].drop("G3")
                corr_series = corr_series.reindex(
                    corr_series.abs().sort_values(ascending=False).index
                )

                corr_top_df = corr_series.head(10).reset_index()
                corr_top_df.columns = ["特征", "与G3的相关系数"]
                corr_top_df["与G3的相关系数"] = corr_top_df["与G3的相关系数"].round(3)

                col_corr1, col_corr2 = st.columns(2)

                with col_corr1:
                    st.bar_chart(corr_top_df.set_index("特征")[["与G3的相关系数"]])

                with col_corr2:
                    st.dataframe(corr_top_df, use_container_width=True)

                st.info("相关系数的绝对值越大，说明该数值特征与最终成绩 G3 的线性关系越明显。通常 G1、G2 会与 G3 有较强相关性。")
            else:
                st.warning("无法进行相关性分析，因为数据集中没有 G3 字段。")

            st.subheader("8. 数据分析结论")

            corr_g1 = data_df["G1"].corr(data_df["G3"])
            corr_g2 = data_df["G2"].corr(data_df["G3"])

            if corr_g2 >= corr_g1:
                main_score_factor = "G2 第二阶段成绩"
            else:
                main_score_factor = "G1 第一阶段成绩"

            low_score_count = int((data_df["G3"] < 10).sum())
            low_score_rate = round(low_score_count / total_students * 100, 1)

            st.write(f"1. 数据集中共有 **{total_students}** 名学生，最终成绩 G3 的平均分为 **{avg_g3}**。")
            st.write(f"2. 按 G3 < 10 作为高风险标准，共有 **{low_score_count}** 名学生处于高风险区间，占比 **{low_score_rate}%**。")
            st.write(f"3. 从相关性结果看，**{main_score_factor}** 与最终成绩 G3 的关系较强，说明阶段性成绩对最终成绩预测非常关键。")
            st.write("4. 学习时间、缺勤次数、过去挂科次数等因素也可以作为学业风险预警的重要参考。")
            st.write("5. 这些数据分析结果可以放入课程报告和课堂 PPT 中，用来说明模型特征选择和系统设计的合理性。")


# =========================
# 模型评估
# =========================
elif page == "模型评估":
    st.header("📊 模型评估")

    st.write("""
    本页面用于展示学生成绩预测模型在测试集上的表现。
    通过 MAE、RMSE 和 R² 等指标，可以判断模型预测结果的准确程度。
    """)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("MAE 平均绝对误差", metrics.get("MAE", "暂无"))

        with col2:
            st.metric("RMSE 均方根误差", metrics.get("RMSE", "暂无"))

        with col3:
            st.metric("R² 决定系数", metrics.get("R2", "暂无"))

        st.subheader("模型基本信息")

        info_df = pd.DataFrame({
            "项目": ["模型名称", "训练集数量", "测试集数量", "特征数量"],
            "内容": [
                metrics.get("模型名称", "随机森林回归模型"),
                metrics.get("训练集数量", "暂无"),
                metrics.get("测试集数量", "暂无"),
                metrics.get("特征数量", "暂无")
            ]
        })

        st.table(info_df)

        st.subheader("指标解释")

        st.write("""
        - **MAE**：平均绝对误差，表示预测成绩与真实成绩平均相差多少分，数值越小越好。
        - **RMSE**：均方根误差，对较大的预测误差更加敏感，数值越小越好。
        - **R²**：决定系数，表示模型对成绩变化的解释能力，越接近 1 说明模型效果越好。
        """)

    else:
        st.warning("暂未找到 model_metrics.json，请先运行 train_model.py 生成模型评估文件。")

    if EVALUATION_PATH.exists():
        evaluation_df = pd.read_csv(EVALUATION_PATH)

        st.subheader("真实成绩与预测成绩对比")
        st.dataframe(evaluation_df, use_container_width=True)

        if {"真实成绩", "预测成绩"}.issubset(evaluation_df.columns):
            true_col = "真实成绩"
            pred_col = "预测成绩"
        elif {"真实G3", "预测G3"}.issubset(evaluation_df.columns):
            true_col = "真实G3"
            pred_col = "预测G3"
        else:
            true_col = None
            pred_col = None

        if true_col and pred_col:
            st.subheader("前 30 个测试样本对比图")
            chart_df = evaluation_df[[true_col, pred_col]].head(30)
            st.line_chart(chart_df)

        if "误差" in evaluation_df.columns:
            error_col = "误差"
        elif "预测误差" in evaluation_df.columns:
            error_col = "预测误差"
        else:
            error_col = None

        if error_col:
            st.subheader("误差分析")

            avg_error = evaluation_df[error_col].abs().mean()
            max_error = evaluation_df[error_col].abs().max()

            col4, col5 = st.columns(2)

            with col4:
                st.metric("平均误差", round(avg_error, 2))

            with col5:
                st.metric("最大误差", round(max_error, 2))
        else:
            st.info("当前 evaluation_results.csv 中没有找到误差列，暂不展示误差分析。")

    else:
        st.warning("暂未找到 evaluation_results.csv，请先运行 train_model.py 生成测试集预测结果。")


# =========================
# 特征重要性
# =========================
elif page == "特征重要性":
    st.header("📌 特征重要性分析")

    st.write("""
    本页面用于展示不同输入特征对学生最终成绩预测结果的影响程度。
    特征重要性越高，说明该因素在模型预测中起到的作用越大。
    """)

    if FEATURE_IMPORTANCE_PATH.exists():
        feature_df = pd.read_csv(FEATURE_IMPORTANCE_PATH)

        if "importance" not in feature_df.columns:
            st.error("feature_importance.csv 中没有找到 importance 列，请检查特征重要性文件。")
            st.stop()

        feature_df = feature_df.sort_values("importance", ascending=False)

        if "feature_cn" in feature_df.columns:
            name_col = "feature_cn"
        elif "feature" in feature_df.columns:
            name_col = "feature"
        else:
            name_col = feature_df.columns[0]

        st.subheader("前 10 个重要特征")

        top10 = feature_df.head(10).copy()

        chart_df = top10[[name_col, "importance"]]
        chart_df = chart_df.rename(columns={
            name_col: "特征名称",
            "importance": "重要性"
        })

        st.bar_chart(chart_df.set_index("特征名称"))

        st.subheader("特征重要性表格")

        display_df = feature_df.copy()
        rename_dict = {
            "feature": "原始特征名",
            "feature_cn": "特征名称",
            "importance": "重要性"
        }
        display_df = display_df.rename(columns=rename_dict)

        st.dataframe(display_df, use_container_width=True)

        most_important = feature_df.iloc[0]

        st.info(
            f"当前模型中最重要的特征是：**{most_important[name_col]}**，"
            f"重要性得分为 **{round(float(most_important['importance']), 4)}**。"
        )

        st.subheader("结果解释")

        st.write("""
        从特征重要性结果可以看出，模型会更关注对最终成绩影响较大的因素。
        如果 G1、G2 阶段成绩排名靠前，说明学生前期学习表现对最终成绩预测非常关键；
        如果缺勤次数、学习时间、挂科次数等特征排名靠前，说明学习行为因素也会影响成绩预测结果。
        """)

    else:
        st.warning("暂未找到 feature_importance.csv，请先运行 train_model.py 生成特征重要性文件。")


# =========================
# 项目介绍
# =========================
elif page == "项目介绍":
    st.header("📖 项目介绍")

    st.write("""
    本项目是一个基于机器学习的学生成绩预测平台。

    系统通过输入学生的基本信息、家庭背景、学习时间、缺勤次数以及阶段成绩，
    使用训练好的机器学习模型预测学生的最终成绩 G3。

    该系统可以用于课堂机器学习项目展示，体现数据处理、模型训练、模型保存和 Web 平台部署的完整流程。
    """)

    st.subheader("项目流程")

    st.write("""
    1. 获取学生成绩数据集  
    2. 对数据进行预处理  
    3. 选择特征和目标变量  
    4. 使用随机森林回归模型进行训练  
    5. 保存训练好的模型  
    6. 使用 Streamlit 搭建网页预测平台  
    7. 实现成绩预测、批量预测、数据分析、模型评估和特征重要性展示  
    """)


# =========================
# 模型说明
# =========================
elif page == "模型说明":
    st.header("🧠 模型说明")

    st.write("""
    本系统使用的是随机森林回归模型 Random Forest Regressor。

    随机森林是一种集成学习算法，它通过构建多棵决策树进行预测，
    最终结果由多棵树共同决定。相比单棵决策树，随机森林通常具有更好的稳定性和泛化能力。
    """)

    st.subheader("输入特征")

    st.write("""
    本模型使用的主要特征包括：

    - 学生基本信息：性别、年龄、居住地址
    - 家庭背景：家庭规模、父母教育水平、家庭关系
    - 学习情况：学习时间、是否补习、是否有家庭支持
    - 行为习惯：外出频率、饮酒频率、健康状况
    - 学业表现：G1、G2 阶段成绩
    - 缺勤情况：absences
    """)

    st.subheader("输出结果")

    st.write("""
    模型输出学生最终成绩 G3 的预测值，并根据预测成绩划分为：

    - 优秀
    - 良好
    - 及格
    - 不及格

    同时给出对应的学业风险等级和学习建议。
    """)
