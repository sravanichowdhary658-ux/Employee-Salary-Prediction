# ==========================================
# Employee Salary Prediction System
# Data Preprocessing
# ==========================================

# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv("employee_salary_dataset.csv")

# Display first 5 rows
print("First 5 Rows of Dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Check dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Check shape after removing duplicates
print("\nDataset Shape After Removing Duplicates:")
print(df.shape)


# Display first 5 rows after encoding
print("\nDataset After Encoding:")
print(df.head())

# Check data types
print("\nData Types:")
print(df.dtypes)

# Save cleaned dataset
df.to_csv("employee_salary_dataset_cleaned.csv", index=False)

print("\n======================================")
print("Data Preprocessing Completed Successfully!")
print("Cleaned dataset saved as:")
print("employee_salary_dataset_cleaned.csv")
print("======================================")