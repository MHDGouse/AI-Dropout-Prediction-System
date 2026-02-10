import pandas as pd

data = pd.read_csv("student_dropout_data.csv")

def counselling_plan(student):
    plans = []

    if student['GPA'] < 4:
        plans.append("Academic mentorship & remedial classes")

    if student['Stress_Level'] > 7:
        plans.append("Mental health counselling")

    if student['Family_Income'] < 10000:
        plans.append("Financial aid & scholarship support")

    if student['Attendance'] < 60:
        plans.append("Attendance monitoring & parental contact")

    return plans

student = data.iloc[10]
print("Student Data:\n", student)
print("\nRecommended Counselling Actions:")
print(counselling_plan(student))
