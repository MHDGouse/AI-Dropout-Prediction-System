import pandas as pd
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

data = pd.read_csv("student_dropout_data.csv")

X = data.drop('Dropout', axis=1)
y = data['Dropout']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

explainer = shap.Explainer(model)
shap_values = explainer(X_test)

shap.summary_plot(shap_values, X_test)
