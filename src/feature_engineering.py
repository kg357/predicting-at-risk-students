import pandas as pd


# Load datasets

assessmentsDataFrame = pd.read_csv("data/assessments.csv")
coursesDataFrame = pd.read_csv("data/courses.csv")
studentAssessmentDataFrame = pd.read_csv("data/studentAssessment.csv")
studentInfoDataFrame = pd.read_csv("data/studentInfo.csv")
studentRegistrationDataFrame = pd.read_csv("data/studentRegistration.csv")
studentVleDataFrame = pd.read_csv("data/studentVle.csv")
vleDataFrame = pd.read_csv("data/vle.csv")


# Create a new column 'at_risk' in studentInfoDataFrame where 1 indicates at risk (Fail or Withdrawn) and 0 
# indicates not at risk (Pass or Distinction)
studentInfoDataFrame["at_risk"] = studentInfoDataFrame["final_result"].isin(["Fail", "Withdrawn"]).astype(int) 


# Merge studentInfoDataFrame with coursesDataFrame to calculate duration and the mid term of course
# using module_presentation_length

base_df = pd.merge(
    studentInfoDataFrame,
    coursesDataFrame,
    on=['code_module', 'code_presentation'],
    how="left"
)

print(base_df.head())         
print(base_df.shape)           
print(base_df.columns) 
print(base_df.isnull().sum())        


# Create new column called midterm_cutoff that calculates the mid term of the course using module_presentation_length
# Use floor integer division to get the mid term of the course in days
base_df["midterm_cutoff"] = base_df["module_presentation_length"] // 2   

print(base_df.head())  


# Objective is to predict students who will fail or withdraw after the midterm cutoff so exclude all students who have
# already withdrawn from the course before the midterm cutoff 

# Merge base dataframe with studentRegistration data frame to filter out students who have withdrawn before midterm_cutoff 
# date
base_df = pd.merge(
    base_df,
    studentRegistrationDataFrame,
    on=['code_module', 'code_presentation', 'id_student'],
    how="left"
)
print(base_df.head()) 
print(base_df.shape)           
print(base_df.columns) 

# Keep all students who withdrew after the midterm cutoff date, or have not withdrawn from the course 
# (date_unregistration is null) and registered on or before the midterm cutoff date
base_df = base_df[((base_df["date_unregistration"] > base_df["midterm_cutoff"]) | (base_df["date_unregistration"].isnull())) 
                  & (base_df["date_registration"] <= base_df["midterm_cutoff"])
]
# Note: row count has decreased from 32593 to 24592

print("\n")
print("Base_df:")
print(base_df.head()) 
print(base_df.shape) 
print(base_df.columns) 



# Analyse each students academic performance up until the midterm cut off date

# Merge assessment datasets to understand the assessments and how the students performed
assessments_df = pd.merge(
    studentAssessmentDataFrame,
    assessmentsDataFrame,
    on=['id_assessment'],
    how="left"
)
print("\n")
print("assessments_df after merging with studentAssessmentDataFrame:")
print(assessments_df.head()) 
print(assessments_df.shape)           
print(assessments_df.columns) 



# Merge base_df with assessments_df to understand which assessments occurred before or on the midterm cutoff date
assessments_df = pd.merge(
    base_df[['code_module', 'code_presentation', 'id_student', 'midterm_cutoff']],
    assessments_df,
    on=['code_module', 'code_presentation', 'id_student'],
    how="inner"
)
print("\n")
print("assessments_df after merging with base_df:")
print(assessments_df.head()) 
print(assessments_df.shape)           
print(assessments_df.columns) 

# Filter assessments_df to only include assessments submitted before or on the midterm cutoff date
assessments_df = assessments_df[assessments_df["date_submitted"] <= assessments_df["midterm_cutoff"]]
print("\n")
print("assessments_df after filtering by midterm cutoff:")
print(assessments_df.head()) 
print(assessments_df.shape)           
print(assessments_df.columns) 
# Assumption: all submitted assessments before or during the midterm cutoff are graded at the time of prediction.
# In reality, some grades may not have been available when the prediction is made so including it can 
# reduce the model's reliability in real world scenarios.


# Identify late submissions, may be an indication of poor time management or academic difficulty