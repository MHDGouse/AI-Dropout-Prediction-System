import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Dataset & Train Model
# -------------------------------
data = pd.read_csv("student_dropout_data.csv")

X = data.drop("Dropout", axis=1)
y = data["Dropout"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# -------------------------------
# Counselling Recommendation
# -------------------------------
def counselling_plan(student):
    plans = []

    if student["GPA"] < 4:
        plans.append("📘 Academic mentorship & remedial classes")

    if student["Stress_Level"] > 7:
        plans.append("🧠 Mental health counselling")

    if student["Family_Income"] < 10000:
        plans.append("💰 Financial aid & scholarship support")

    if student["Attendance"] < 60:
        plans.append("📊 Attendance monitoring & parental alert")

    if len(plans) == 0:
        plans.append("✅ Student is stable — regular monitoring suggested")

    return plans

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="AI Dropout Prediction System", layout="centered")

st.title("🎓 AI-Based Dropout Prediction & Counselling System")
st.write("Enter student details to predict dropout risk and receive counselling recommendations.")

# -------------------------------
# Input Form
# -------------------------------
with st.form("student_form"):
    GPA = st.slider("GPA", 0.0, 10.0, 6.0)
    Attendance = st.slider("Attendance (%)", 0, 100, 75)
    Backlogs = st.slider("Number of Backlogs", 0, 10, 0)
    Stress_Level = st.slider("Stress Level (1-10)", 1, 10, 5)
    Sleep_Hours = st.slider("Sleep Hours", 0.0, 10.0, 7.0)
    Family_Income = st.number_input("Family Monthly Income (₹)", 1000, 100000, 20000)
    Scholarship = st.selectbox("Scholarship", [0, 1])
    LMS_Logins = st.slider("LMS Logins per Month", 0, 150, 50)
    Assignment_Delay = st.slider("Assignment Delay (days)", 0, 30, 2)
    Peer_Score = st.slider("Peer Interaction Score (1-10)", 1, 10, 6)

    submit = st.form_submit_button("🔍 Predict Dropout Risk")

# -------------------------------
# Prediction
# -------------------------------
if submit:
    student_data = pd.DataFrame([{
        "GPA": GPA,
        "Attendance": Attendance,
        "Backlogs": Backlogs,
        "Stress_Level": Stress_Level,
        "Sleep_Hours": Sleep_Hours,
        "Family_Income": Family_Income,
        "Scholarship": Scholarship,
        "LMS_Logins": LMS_Logins,
        "Assignment_Delay": Assignment_Delay,
        "Peer_Score": Peer_Score
    }])

    prediction = model.predict(student_data)[0]
    probability = model.predict_proba(student_data)[0][1]

    # Risk Level
    if probability < 0.4:
        risk = "🟢 LOW RISK"
    elif probability < 0.7:
        risk = "🟡 MEDIUM RISK"
    else:
        risk = "🔴 HIGH RISK"

    st.subheader("📌 Prediction Result")
    st.write(f"**Dropout Risk Level:** {risk}")
    st.write(f"**Dropout Probability:** {probability:.2f}")

    st.subheader("🎯 Recommended Counselling Actions")
    for plan in counselling_plan(student_data.iloc[0]):
        st.write(plan)
