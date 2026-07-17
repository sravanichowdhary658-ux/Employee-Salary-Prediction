# ==========================================
# Employee Salary Prediction System
# Interactive Prediction
# ==========================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv(r"C:\Users\USER\OneDrive\Desktop\Employee-Salary-Prediction\employee_salary_dataset_cleaned.csv")

# ==========================================
# Encode Categorical Columns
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
# Train Model
# ==========================================

model = RandomForestRegressor(random_state=42)
model.fit(X, y)

print("\n======================================")
print(" Employee Salary Prediction System")
print("======================================")

# ==========================================
# User Inputs
# ==========================================

employee_id = int(input("Employee ID : "))
age = int(input("Age : "))

gender = input("Gender (Male/Female): ").strip()

education = input(
    "Education (Bachelor's/Master's/PhD): "
).strip()

experience = int(input("Years of Experience : "))

job = input(
    "Job Role (Developer/Data Analyst/Manager/Designer/Tester): "
).strip()

skills = int(input("Skills Score (1-10): "))

certifications = int(input("Number of Certifications : "))

company = input(
    "Company Type (Startup/MNC/Medium Scale): "
).strip()

hours = int(input("Work Hours Per Week : "))

# ==========================================
# Encode User Inputs
# ==========================================

try:
    gender = gender_encoder.transform([gender])[0]
    education = education_encoder.transform([education])[0]
    job = job_encoder.transform([job])[0]
    company = company_encoder.transform([company])[0]

except ValueError:
    print("\nInvalid input!")
    print("\nUse only values available in the dataset.")

    print("\nGender:")
    print(list(gender_encoder.classes_))

    print("\nEducation:")
    print(list(education_encoder.classes_))

    print("\nJob Roles:")
    print(list(job_encoder.classes_))

    print("\nCompany Types:")
    print(list(company_encoder.classes_))

    exit()

# ==========================================
# Prediction
# ==========================================

prediction = model.predict([[
    employee_id,
    age,
    gender,
    education,
    experience,
    job,
    skills,
    certifications,
    company,
    hours
]])

print("\n======================================")
print("Predicted Employee Salary")
print("======================================")
print(f"₹ {prediction[0]:,.2f}")
print("======================================")