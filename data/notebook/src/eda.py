# ==========================================
# Employee Salary Prediction System
# Exploratory Data Analysis (EDA)
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned dataset
df = pd.read_csv("employee_salary_dataset_cleaned.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Correlation Matrix
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# Average Salary by Education Level
print("\nAverage Salary by Education Level:")
print(df.groupby("EducationLevel")["Salary"].mean())

# Average Salary by Job Role
print("\nAverage Salary by Job Role:")
print(df.groupby("JobRole")["Salary"].mean())

# Average Salary by Company Type
print("\nAverage Salary by Company Type:")
print(df.groupby("CompanyType")["Salary"].mean())