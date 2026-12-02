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
# 1 indicates a late submission and 0 indicates an on-time submission, where date is the deadline

assessments_df["is_late"] = (assessments_df["date_submitted"] > assessments_df["date"]).astype(int)


# Mark submissions with missing deadlines as unknown, exclude these values from calculatting mean
assessments_df.loc[assessments_df["date"].isnull(), "is_late"] = pd.NA


print("\n")
print("Assessment late submissions:")
print(assessments_df[["date_submitted", "date", "is_late"]].head())


# assessments_df contains multiple rows for each student, next step is to aggregate so there is one row per student,

# Groups the rows with the same code_module (identification of course), code_presentation (identification of specific 
# semester), and id_student. Then calculates the average score, minimum score, maximum score, number of assessments 
# submitted, and number of late submissions for each student. The result is a new DataFrame with one row per student.
assessment_features_df = assessments_df.groupby(
    ["code_module", "code_presentation", "id_student"]
).agg(
    avg_score=("score", "mean"),
    min_score=("score", "min"),
    max_score=("score", "max"),
    num_assessments=("id_assessment", "count"),
    num_late_submissions=("is_late", "sum")
).reset_index()

print("\n")
print("Aggregated assessment features:")
print(assessment_features_df.head())
print(assessment_features_df.shape)
print(assessment_features_df.isnull().sum())
# Assumption: is_late counts known late submittions, deadlines that have missing values are excluded, therefore,
# the number of late submissions may be underestimated. Assumption is that students with missing deadlines are not
# late but this may not be true.



# Merge dataset with base_df, left join to preserve students who have not submitted any assessments
base_df = pd.merge(
    base_df,
    assessment_features_df,
    on=["code_module", "code_presentation", "id_student"],
    how="left",
)

assessment_count_columns = [
    "num_assessments",
    "num_late_submissions"
]

base_df[assessment_count_columns] = (
    base_df[assessment_count_columns].fillna(0)
)

print("\n")
print("base_df after merging assessment features:")
print(base_df.head())
print(base_df.shape)
print(base_df.columns)
print(base_df.isnull().sum())





# Measure student interaction with course materials on or before the midterm cutoff date using virtual learning
# environment (VLE) datasets.

# Merge studentVleDataFrame with base_df to attach the midterm cutoff
# use inner join to only keep students who are in both datasets
engagement_df = pd.merge(
    studentVleDataFrame,
    base_df[["code_module", "code_presentation", "id_student", "midterm_cutoff"]],
    on=["code_module", "code_presentation", "id_student"],
    how="inner"
)

print("\n")
print("Engagement data after merging:")
print(engagement_df.head())
print(engagement_df.shape)


# Exclude interactions that occurred after midterm cutoff
# The date is when student interacted with the VLE
engagement_df = engagement_df[engagement_df["date"] <= engagement_df["midterm_cutoff"]]

print("\n")
print("Engagement data after filtering:")
print(engagement_df.head())
print(engagement_df.shape)


# Aggregate engagement records into one row per student enrollment
# id_site identifies the learning resource
# sum_click is the number of clicks on the resource (id_site) on the date of interaction (date column name)
# nunique_resources counts number of unique values excluding missing values
engagement_features_df = engagement_df.groupby(
    ["code_module", "code_presentation", "id_student"]
).agg(
    total_clicks=("sum_click", "sum"),
    active_days=("date", "nunique"),
    unique_resources=("id_site", "nunique")
).reset_index()

# Calculate average clicks per active day
engagement_features_df["avg_daily_clicks"] = (
    engagement_features_df["total_clicks"] /
    engagement_features_df["active_days"]
)

print("\n")
print("Aggregated engagement features:")
print(engagement_features_df.head())
print(engagement_features_df.shape)




# Merge aggregated engagement features into base_df
base_df = pd.merge(
    base_df,
    engagement_features_df,
    on=["code_module", "code_presentation", "id_student"],
    how="left",
    validate="one_to_one"
)

engagement_columns = [
    "total_clicks",
    "active_days",
    "unique_resources",
    "avg_daily_clicks"
]

# Students without recorded engagement have zero recorded activity
base_df[engagement_columns] = base_df[engagement_columns].fillna(0)

print("\n")
print("base_df after merging engagement features:")
print(base_df.head())
print(base_df.shape)
print(base_df.isnull().sum())


# Feature engineering decisions and trade-offs:
# - Click counts measure interaction with course materials, but do not necessarily measure learning or understanding.
# - Average daily clicks are calculated across recorded active days rather than all days of the course.
# - Missing engagement records are treated as zero recorded engagement, although students may have studied offline.



# Discussion forum features

# Merge engagement records with VLE resource information
forum_df = pd.merge(
    engagement_df,
    vleDataFrame[
        ["code_module", "code_presentation", "id_site", "activity_type"]
    ],
    on=["code_module", "code_presentation", "id_site"],
    how="inner",
    validate="many_to_one"
)

# Keep only discussion forum interactions
# Project specifically requires analysing discussion forum activity types
forum_df = forum_df[forum_df["activity_type"] == "forumng"]

print("\n")
print("Discussion forum records:")
print(forum_df.head())
print(forum_df.shape)


# Aggregate discussion forum activity per student enrollment
forum_features_df = forum_df.groupby(
    ["code_module", "code_presentation", "id_student"]
).agg(
    forum_clicks=("sum_click", "sum"),
    forum_active_days=("date", "nunique"),
    unique_forums=("id_site", "nunique")
).reset_index()

print("\n")
print("Aggregated forum features:")
print(forum_features_df.head())


# Merge discussion forum features into base_df
base_df = pd.merge(
    base_df,
    forum_features_df,
    on=["code_module", "code_presentation", "id_student"],
    how="left",
    validate="one_to_one"
)

forum_columns = [
    "forum_clicks",
    "forum_active_days",
    "unique_forums"
]

# Students without recorded forum activity have zero recorded interactions
base_df[forum_columns] = base_df[forum_columns].fillna(0)

print("\n")
print("base_df after merging forum features:")
print(base_df.head())
print(base_df.shape)
print(base_df.isnull().sum())



# Remove columns that reveal future outcomes, prevent data leakage
# Keep at_risk because it is the target variable, not input feature of prediction model
base_df = base_df.drop(columns=[
    "final_result",
    "date_unregistration"
])


# Verify final dataset
print("\n")
print("Final feature dataset:")
print(base_df.head())
print(base_df.shape)
print(base_df.columns)
print(base_df.isnull().sum())

print("\n")
print("Target distribution:")
print(base_df["at_risk"].value_counts())
print(base_df["at_risk"].value_counts(normalize=True) * 100)


# Visualize target distribution after midterm filtering
base_df["at_risk"].value_counts().sort_index().plot(kind="bar")

plt.title("Target Distribution After Midterm Filtering")
plt.xlabel("Student Risk Status")
plt.ylabel("Number of Student Enrollments")
plt.xticks([0, 1], ["Not At Risk", "At Risk"], rotation=0)
plt.tight_layout()
plt.show()


# Save the feature engineered dataset
base_df.to_csv("data/engineered_features.csv", index=False)

print("Feature engineering completed successfully.")