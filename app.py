from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# ==============================
# LOAD MACHINE LEARNING MODEL
# ==============================

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "student_model.pkl")

# Load original dataset for analytics
df = pd.read_csv(BASE_DIR / "data" / "student.csv")


# ==============================
# CUSTOM CSS
# ==============================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

/* MAIN CONTENT */
[data-testid="stMain"] {
    background-color: #0B1220;
}

/* GENERAL TEXT */
.stApp p,
.stApp li,
.stApp span,
.stApp label {
    color: #E2E8F0;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #111C30;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #E2E8F0 !important;
}

/* INPUT LABELS */
.stNumberInput label,
.stSelectbox label,
.stSlider label {
    color: #CBD5E1 !important;
    font-weight: 600;
}

/* INPUT BOXES */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    border-radius: 8px;
}

/* SELECTED VALUE */
.stSelectbox div[data-baseweb="select"] * {
    color: #0F172A !important;
}

/* SLIDER */
.stSlider [data-testid="stTickBar"] {
    color: #CBD5E1 !important;
}

/* BUTTON */
div.stButton > button {
    background: linear-gradient(90deg, #0891B2, #2563EB);
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 13px 25px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0E7490, #1D4ED8);
    color: #FFFFFF !important;
    border: 1px solid #38BDF8;
}

/* METRIC CARD */
[data-testid="stMetric"] {
    background-color: #172942;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #2563EB;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-size: 35px !important;
    font-weight: 700;
}

/* EXPANDER */
[data-testid="stExpander"] {
    background-color: #14243D;
    border: 1px solid #334155;
    border-radius: 10px;
}

/* FOOTER */
.stCaption {
    color: #94A3B8 !important;
}

/* STREAMLIT TOP HEADER */
[data-testid="stHeader"] {
    background-color: #0B1220 !important;
}

/* SUCCESS MESSAGE */
[data-testid="stAlert"] {
    background-color: #12352B !important;
    border: 1px solid #16A34A !important;
    border-radius: 10px;
}

[data-testid="stAlert"] p {
    color: #86EFAC !important;
    font-weight: 600;
}

/* EXPANDER */
[data-testid="stExpander"] {
    background-color: #14243D !important;
    border: 1px solid #334155 !important;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #F8FAFC !important;
}

[data-testid="stExpander"] summary:hover {
    color: #38BDF8 !important;
}

/* REMOVE UNNECESSARY FOCUS OUTLINE */
[data-testid="stExpander"]:focus-within {
    border-color: #38BDF8 !important;
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.title("🎓 Student Performance Predictor")

    st.markdown("---")

    st.subheader("MODEL INFORMATION")

    st.write("**Algorithm:** Linear Regression")
    st.write("**Dataset:** Student Performance Factors")
    st.write("**Training Split:** 80%")
    st.write("**Testing Split:** 20%")

    st.markdown("---")

    st.caption("Student Academic Performance Predictor")
    st.caption("Machine Learning Project")


# ==============================
# DATA ANALYTICS
# ==============================

st.markdown("---")

st.header("📊 Student Data Analytics")

st.write(
    "Explore student performance data through "
    "the following visualizations."
)

# FIRST ROW: SCORE DISTRIBUTION AND STUDY HOURS

col1, col2 = st.columns(2)

with col1:

    st.subheader("Exam Score Distribution")

    score_bins = [50, 60, 70, 80, 90, 100, 110]

    score_labels = [
        "50-59",
        "60-69",
        "70-79",
        "80-89",
        "90-99",
        "100-109"
    ]

    score_groups = pd.cut(
        df["Exam_Score"],
        bins=score_bins,
        labels=score_labels,
        right=False
    )

    score_counts = (
        score_groups
        .value_counts(sort=False)
        .rename_axis("Score Range")
        .reset_index(name="Number of Students")
    )

    st.bar_chart(
        score_counts,
        x="Score Range",
        y="Number of Students"
    )


with col2:

    st.subheader("Study Hours vs Exam Score")

    st.scatter_chart(
        df,
        x="Hours_Studied",
        y="Exam_Score"
    )


# SECOND ROW: ATTENDANCE

st.subheader("Attendance vs Exam Score")

st.scatter_chart(
    df,
    x="Attendance",
    y="Exam_Score"
)


# CORRELATION HEATMAP

st.subheader("Correlation Heatmap")

correlation_data = df[
    [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Motivation_Level",
        "Exam_Score"
    ]
].copy()

correlation_data = pd.get_dummies(
    correlation_data,
    columns=["Motivation_Level"],
    drop_first=True,
    dtype=int
)

correlation_matrix = correlation_data.corr()

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="Blues",
    fmt=".2f",
    linewidths=0.5,
    vmin=-1,
    vmax=1,
    ax=ax
)

ax.set_title("Student Performance Correlation")

st.pyplot(fig)

plt.close(fig)


# ==============================
# MODEL PERFORMANCE DASHBOARD
# ==============================

st.markdown("---")

st.header("🤖 Model Performance Dashboard")

st.write(
    "Evaluate how well the Linear Regression model "
    "predicts student examination scores."
)

# PREPARE EVALUATION DATA

performance_df = df[
    [
        "Hours_Studied",
        "Attendance",
        "Motivation_Level",
        "Sleep_Hours",
        "Exam_Score"
    ]
].dropna().copy()

performance_df = pd.get_dummies(
    performance_df,
    columns=["Motivation_Level"],
    drop_first=True,
    dtype=int
)

X_eval = performance_df.drop("Exam_Score", axis=1)
y_eval = performance_df["Exam_Score"]

# USE THE SAME TEST SPLIT AS MODEL TRAINING

X_train_eval, X_test_eval, y_train_eval, y_test_eval = train_test_split(
    X_eval,
    y_eval,
    test_size=0.2,
    random_state=42
)

# GENERATE PREDICTIONS

y_pred_eval = model.predict(X_test_eval)

# CALCULATE MODEL METRICS

mae = mean_absolute_error(y_test_eval, y_pred_eval)

mse = mean_squared_error(y_test_eval, y_pred_eval)

rmse = mse ** 0.5

r2 = r2_score(y_test_eval, y_pred_eval)

# DISPLAY METRICS

st.subheader("Model Evaluation Metrics")

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric(
        label="Mean Absolute Error (MAE)",
        value=f"{mae:.2f}"
    )

with metric2:
    st.metric(
        label="Root Mean Squared Error (RMSE)",
        value=f"{rmse:.2f}"
    )

with metric3:
    st.metric(
        label="R² Score",
        value=f"{r2:.3f}"
    )

st.caption(
    "Evaluation metrics are calculated using the 20% test dataset."
)

# ACTUAL VS PREDICTED GRAPH

st.markdown("---")

st.subheader("Actual vs Predicted Exam Scores")

fig, ax = plt.subplots(figsize=(9, 5))

ax.scatter(
    y_test_eval,
    y_pred_eval,
    alpha=0.5,
    color="#2563EB",
    edgecolors="none"
)

# PERFECT PREDICTION REFERENCE LINE

min_score = min(y_test_eval.min(), y_pred_eval.min())
max_score = max(y_test_eval.max(), y_pred_eval.max())

ax.plot(
    [min_score, max_score],
    [min_score, max_score],
    linestyle="--",
    color="#F97316",
    label="Perfect Prediction"
)

ax.set_xlabel("Actual Exam Score")
ax.set_ylabel("Predicted Exam Score")
ax.set_title("Actual vs Predicted Values")
ax.legend()
ax.grid(alpha=0.2)

st.pyplot(fig)

plt.close(fig)

st.caption(
    "Points closer to the dashed line indicate more accurate predictions."
)

# PREDICTION ERROR DISTRIBUTION

st.markdown("---")

st.subheader("Prediction Error Distribution")

prediction_errors = y_test_eval - y_pred_eval

fig, ax = plt.subplots(figsize=(9, 4))

sns.histplot(
    prediction_errors,
    bins=25,
    kde=True,
    color="#2563EB",
    ax=ax
)

ax.axvline(
    0,
    color="#F97316",
    linestyle="--",
    label="Zero Error"
)

ax.set_xlabel("Prediction Error (Actual - Predicted)")
ax.set_ylabel("Number of Students")
ax.set_title("Distribution of Prediction Errors")
ax.legend()

st.pyplot(fig)

plt.close(fig)

# ==============================
# MAIN DASHBOARD
# ==============================

st.markdown(
    '<div class="main-title">Student Academic Performance</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle"> Prediction Dashboard | Machine Learning</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown(
    '<div class="section-title">Student Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the student's information below to predict their exam score."
)

# ==============================
# INPUT SECTION
# ==============================

col1, col2 = st.columns(2)

with col1:

    hours = st.number_input(
        "Hours Studied",
        min_value=1,
        max_value=44,
        value=20
    )

    attendance = st.slider(
        "Attendance (%)",
        min_value=60,
        max_value=100,
        value=80
    )

with col2:

    sleep = st.number_input(
        "Sleep Hours",
        min_value=4,
        max_value=10,
        value=7
    )

    motivation = st.selectbox(
        "Motivation Level",
        ["High", "Medium", "Low"]
    )

st.markdown("---")

# ==============================
# PREDICTION
# ==============================

if st.button("GENERATE PREDICTION"):

    motivation_low = 1 if motivation == "Low" else 0
    motivation_medium = 1 if motivation == "Medium" else 0

    input_data = pd.DataFrame([{
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Sleep_Hours": sleep,
        "Motivation_Level_Low": motivation_low,
        "Motivation_Level_Medium": motivation_medium
    }])

    prediction = model.predict(input_data)[0]

    st.markdown("---")

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Exam Score",
        value=f"{prediction:.2f}"
    )

    st.success("Prediction generated successfully!")

    with st.expander("View Student Input Details"):

        st.write(f"Hours Studied: {hours}")
        st.write(f"Attendance: {attendance}%")
        st.write(f"Sleep Hours: {sleep}")
        st.write(f"Motivation Level: {motivation}")

# ==============================
# FOOTER
# ==============================

st.markdown("---")

st.caption(
    "Student Performance Predictor | Built with Python, "
    "Streamlit and Scikit-Learn"
)
