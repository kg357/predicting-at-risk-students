import pandas as pd
import matplotlib.pyplot as plt


# Load datasets

assessmentsDataFrame = pd.read_csv("data/assessments.csv")
coursesDataFrame = pd.read_csv("data/courses.csv")
studentAssessmentDataFrame = pd.read_csv("data/studentAssessment.csv")
studentInfoDataFrame = pd.read_csv("data/studentInfo.csv")
studentRegistrationDataFrame = pd.read_csv("data/studentRegistration.csv")
studentVleDataFrame = pd.read_csv("data/studentVle.csv")
vleDataFrame = pd.read_csv("data/vle.csv")



# Inspect dataset structures and missing values

def inspect_dataset(name, df): 
    print(f"{name} DataFrame:")
    print(df.head())          # First 5 rows
    print(df.shape)           # Number of rows and columns
    print(df.columns)         # Column names
    df.info()                 # Data types and non-null counts
    print(df.isnull().sum())  # Examine missing values in each column
    print("\n")


inspect_dataset("assessments", assessmentsDataFrame)
inspect_dataset("courses", coursesDataFrame)
inspect_dataset("studentAssessment", studentAssessmentDataFrame)
inspect_dataset("studentInfo", studentInfoDataFrame)
inspect_dataset("studentRegistration", studentRegistrationDataFrame)
inspect_dataset("studentVle", studentVleDataFrame)
inspect_dataset("vle", vleDataFrame)   


# Analyze the distribution of the target variable (final_result) in studentInfoDataFrame

print("Class distribution of final results:")
print(studentInfoDataFrame['final_result'].value_counts())

studentInfoDataFrame["final_result"].value_counts().plot(kind="bar")
plt.title("Student Outcome Distribution")
plt.xlabel("Outcome")
plt.ylabel("Number of Student Enrollments")
plt.xticks(rotation=0)
plt.show()

# Analyse binary classification distribution: At risk or not at risk based on final_result

# Create a new column 'at_risk' in studentInfoDataFrame where 1 indicates at risk (Fail or Withdrawn) and 0 
# indicates not at risk (Pass or Distinction)
studentInfoDataFrame["at_risk"] = studentInfoDataFrame["final_result"].isin(["Fail", "Withdrawn"]).astype(int) 

print("Class distribution of final results binary:")
print(studentInfoDataFrame['at_risk'].value_counts())

studentInfoDataFrame["at_risk"].value_counts().sort_index().plot(kind="bar") 
plt.title("Binary Student Outcome Distribution")
plt.xlabel("Outcome")
plt.ylabel("Number of Student Enrollments")
plt.xticks([0, 1], ["Not At Risk", "At Risk"], rotation=0)
plt.show()