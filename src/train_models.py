import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# Load the engineered feature dataset
df = pd.read_csv("data/engineered_features.csv")

print(df.head())
print(df.shape)
print(df.isnull().sum())


# Separate input features and target variable
X = df.drop(columns=["at_risk", "id_student"])
y = df["at_risk"]

print("Input features:")
print(X.columns)

print("Target variable:")
print(y.value_counts())


# Split the dataset into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)


# Identify numerical and categorical input features
numerical_columns = X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(exclude="number").columns

print("Numerical features:")
print(numerical_columns)

print("Categorical features:")
print(categorical_columns)


# Use pipeline to execute multiple preprocessing steps sequentially
# Replace missing numerical values and standardise numerical features
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

# Replace missing categorical values and convert categorical values into binary numerical columns.
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# Apply preprocessing

# Learn preprocessing parameters from training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preprocessing to the testing data using previously learned parameters
X_test_processed = preprocessor.transform(X_test)

print("Processed training data:", X_train_processed.shape)
print("Processed testing data:", X_test_processed.shape)


# Apply SMOTE: generates synthetic minority-class samples to balance the training dataset

# Balance the training dataset using SMOTE
smote = SMOTE(random_state=42)

print("Class distribution before SMOTE:")
print(y_train.value_counts())

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_processed,
    y_train
)

print("Class distribution after SMOTE:")
print(y_train_resampled.value_counts())



# Define the five classification models
models = {
    "Random Forest": RandomForestClassifier(
        random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        random_state=42, n_jobs=-1
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Support Vector Machine": SVC(
        random_state=42
    ),
    "Naive Bayes": GaussianNB()
}




# Train and evaluate each model

# Store evaluation results
results = []

for name, model in models.items():
    print(f"\nTraining {name}", flush=True)

    # Train using the balanced training dataset
    model.fit(X_train_resampled, y_train_resampled)

    # Predict using the original testing dataset
    y_pred = model.predict(X_test_processed)

    # Obtain prediction scores for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test_processed)[:, 1]
    else:
        y_scores = model.decision_function(X_test_processed)

    # Calculate evaluation metrics
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_scores)

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    })

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

# Convert results into a DataFrame
results_df = pd.DataFrame(results)

print("\nModel comparison:")
print(results_df.to_string(index=False))




# Demonstrate predictions on unseen student data
demo_model = models["Support Vector Machine"]

demo_predictions = pd.DataFrame({
    "Actual": y_test.to_numpy()[:10],
    "Predicted": demo_model.predict(X_test_processed[:10])
})

print("\nExample student predictions:")
print(demo_predictions.to_string(index=False))




# Save and visualise evaluation results

# Save model evaluation results
results_df.to_csv("results/model_comparison.csv", index=False)

# Visualize model performance
results_df.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Classification Model Performance Comparison")
plt.xlabel("Classification Model")
plt.ylabel("Metric Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()

# Save the graph
plt.savefig("results/model_comparison.png", dpi=300)

plt.show()

