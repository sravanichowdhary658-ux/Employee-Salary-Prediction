# ================================
# Employee Salary Prediction System
# Data Generation
# ================================

# Import Libraries
import numpy as np
import pandas as pd

# Number of employee records
num_records = 2000

# Generate Employee IDs
employee_id = np.arange(1, num_records + 1)

# Generate Age
age = np.random.randint(21, 61, num_records)

# Generate Gender
gender = np.random.choice(["Male", "Female"], num_records)

# Generate Education Level
education_level = np.random.choice(
    ["Bachelor's", "Master's", "PhD"],
    num_records
)

# Generate Years of Experience
years_of_experience = np.random.randint(0, 36, num_records)

# Generate Job Roles
job_role = np.random.choice(
    ["Developer", "Data Analyst", "Manager", "Designer", "Tester"],
    num_records
)

# Generate Skills Score
skills_score = np.random.randint(1, 11, num_records)

# Generate Certifications
certifications = np.random.randint(0, 11, num_records)

# Generate Company Type
company_type = np.random.choice(
    ["Startup", "MNC", "Medium Scale"],
    num_records
)

# Generate Work Hours Per Week
work_hours = np.random.randint(35, 61, num_records)

# Generate Salary
salary = (
    25000
    + (years_of_experience * 5000)
    + (skills_score * 3000)
    + (certifications * 2000)
)

# Add Education Bonus
salary += np.where(education_level == "Bachelor's", 10000, 0)
salary += np.where(education_level == "Master's", 20000, 0)
salary += np.where(education_level == "PhD", 35000, 0)

# Add Random Variation
salary += np.random.randint(-5000, 5001, num_records)

# Create DataFrame
df = pd.DataFrame({
    "EmployeeID": employee_id,
    "Age": age,
    "Gender": gender,
    "EducationLevel": education_level,
    "YearsOfExperience": years_of_experience,
    "JobRole": job_role,
    "SkillsScore": skills_score,
    "Certifications": certifications,
    "CompanyType": company_type,
    "WorkHoursPerWeek": work_hours,
    "Salary": salary
})

# Display first 5 rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Save dataset to CSV
df.to_csv("employee_salary_dataset.csv", index=False)

print("\nDataset created successfully!")
print("File saved as 'employee_salary_dataset.csv'")