# ==========================================
# Employee Salary Prediction System
# Data Visualization
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("employee_salary_dataset_cleaned.csv")

# 1. Scatter Plot - Experience vs Salary
plt.figure(figsize=(8,5))
sns.scatterplot(x="YearsOfExperience", y="Salary", data=df)
plt.title("Experience vs Salary")
plt.show()

# 2. Bar Chart - Average Salary by Job Role
plt.figure(figsize=(8,5))
sns.barplot(x="JobRole", y="Salary", data=df)
plt.title("Average Salary by Job Role")
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 4. Box Plot - Salary by Education Level
plt.figure(figsize=(8,5))
sns.boxplot(x="EducationLevel", y="Salary", data=df)
plt.title("Salary Distribution by Education Level")
plt.show()