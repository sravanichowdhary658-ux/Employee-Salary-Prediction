# ==========================================
# Employee Salary Prediction System
# Machine Learning Model
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("employee_salary_dataset_cleaned.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# ==========================================
# Convert Categorical Columns to Numbers
# ==========================================

gender_encoder = LabelEncoder()
education_encoder = LabelEncoder()
job_encoder = LabelEncoder()
company_encoder = LabelEncoder()

df["Gender"] = gender_encoder.fit_transform(df["Gender"])
df["EducationLevel"] = education_encoder.fit_transform(df["EducationLevel"])
df["JobRole"] = job_encoder.fit_transform(df["JobRole"])
df["CompanyType"] = company_encoder.fit_transform(df["CompanyType"])

# ==========================================
# Features and Target
# ==========================================

X = df.drop("Salary", axis=1)
y = df["Salary"]

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================
# Linear Regression
# ==========================================

lr = LinearRegression()
lr.fit(X_train, y_train)

lr_prediction = lr.predict(X_test)

print("\n========== Linear Regression ==========")
print("MAE :", mean_absolute_error(y_test, lr_prediction))
print("RMSE :", np.sqrt(mean_squared_error(y_test, lr_prediction)))
print("R2 Score :", r2_score(y_test, lr_prediction))

# ==========================================
# Decision Tree
# ==========================================

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)

dt_prediction = dt.predict(X_test)

print("\n========== Decision Tree ==========")
print("MAE :", mean_absolute_error(y_test, dt_prediction))
print("RMSE :", np.sqrt(mean_squared_error(y_test, dt_prediction)))
print("R2 Score :", r2_score(y_test, dt_prediction))

# ==========================================
# Random Forest
# ==========================================

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_prediction = rf.predict(X_test)

print("\n========== Random Forest ==========")
print("MAE :", mean_absolute_error(y_test, rf_prediction))
print("RMSE :", np.sqrt(mean_squared_error(y_test, rf_prediction)))
print("R2 Score :", r2_score(y_test, rf_prediction))

# ==========================================
# Best Model
# ==========================================

print("\n===================================")
print("Best Model: Random Forest Regressor")
print("Model Training Completed Successfully!")
print("===================================")