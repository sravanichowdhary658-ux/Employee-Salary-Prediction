import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv(r"C:\Users\dell\Downloads\Employee-Salary-Prediction-main\Employee-Salary-Prediction-main\employee_salary_dataset_cleaned.csv")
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

gender = input("Gender (Male/Female): ").strip().title()

education = input(
    "Education (Bachelor's/Master's/PhD): "
).strip()

experience = int(input("Years of Experience : "))

job = input(
    "Job Role (Developer/Data Analyst/Manager/Designer/Tester): "
).strip().title()

skills = int(input("Skills Score (1-10): "))

certifications = int(input("Number of Certifications : "))

company = input(
    "Company Type (Startup/MNC/Medium Scale): "
).strip()

if company.lower() == "mnc":
    company = "MNC"
elif company.lower() == "startup":
    company = "Startup"
elif company.lower() == "medium scale":
    company = "Medium Scale"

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

user_data = pd.DataFrame([{
    "EmployeeID": employee_id,
    "Age": age,
    "Gender": gender,
    "EducationLevel": education,
    "YearsOfExperience": experience,
    "JobRole": job,
    "SkillsScore": skills,
    "Certifications": certifications,
    "CompanyType": company,
    "WorkHoursPerWeek": hours
}])

prediction = model.predict(user_data)

print("\n======================================")
print("Predicted Employee Salary")
print("======================================")
print(f"₹ {prediction[0]:,.2f}")
print("======================================")











